import os

import pytest
import torch
import torch.nn.functional as F

from recbole.config import Config
from recbole.data import create_dataset
from recbole.data.interaction import Interaction
from recbole.data.transform import construct_transform
from recbole.model.sequential_recommender.bert4rec import BERT4Rec
from recbole.utils import init_seed


@pytest.fixture(params=["CE", "BPR"])
def model_and_transform(request):
    config = Config(
        model="BERT4Rec",
        dataset="seq_dataset",
        config_dict={
            "data_path": os.path.join(os.path.dirname(__file__), "..", "data"),
            "load_col": None,
            "use_gpu": False,
            "train_neg_sample_args": None,
            "MAX_ITEM_LIST_LENGTH": 5,
            "mask_ratio": 0.4,
            "ft_ratio": 1.0,
            "n_layers": 1,
            "n_heads": 2,
            "hidden_size": 8,
            "inner_size": 16,
            "hidden_dropout_prob": 0.0,
            "attn_dropout_prob": 0.0,
            "loss_type": request.param,
        },
    )
    init_seed(config["seed"], config["reproducibility"])
    dataset = create_dataset(config)
    transform = construct_transform(config)
    model = BERT4Rec(config, dataset)
    with torch.no_grad():
        model.output_bias.copy_(torch.linspace(-0.5, 0.5, model.n_items))
    return model, transform, dataset


def check_loss(model_and_transform, sequences, lengths, labels):
    model, transform, dataset = model_and_transform
    interaction = Interaction(
        {
            model.ITEM_SEQ: torch.tensor(sequences),
            model.ITEM_SEQ_LEN: torch.tensor(lengths),
        }
    )
    interaction = transform(dataset, interaction)
    # The fine-tuning transform masks the final real item in each sequence.
    assert interaction[model.POS_ITEMS][:, -1].tolist() == labels
    assert (interaction[model.POS_ITEMS][:, :-1] == 0).all()
    positions = torch.tensor(lengths) - 1
    output = model(interaction[model.MASK_ITEM_SEQ])
    output = output[torch.arange(len(lengths)), positions]
    positives = torch.tensor(labels)

    if model.loss_type == "CE":
        logits = output @ model.item_embedding.weight[: model.n_items].T
        logits = logits + model.output_bias
        expected = F.cross_entropy(logits, positives)
    else:
        negatives = interaction[model.NEG_ITEMS][:, -1]
        pos_score = (output * model.item_embedding(positives)).sum(-1)
        pos_score = pos_score + model.output_bias[positives]
        neg_score = (output * model.item_embedding(negatives)).sum(-1)
        neg_score = neg_score + model.output_bias[negatives]
        expected = -torch.log(1e-14 + torch.sigmoid(pos_score - neg_score)).mean()

    loss = model.calculate_loss(interaction)
    assert torch.isfinite(loss)
    torch.testing.assert_close(loss, expected)
    loss.backward()
    assert torch.isfinite(model.item_embedding.weight.grad).all()
    assert model.item_embedding.weight.grad[model.mask_token].abs().sum() > 0


def test_loss_includes_first_position(model_and_transform):
    check_loss(model_and_transform, [[1, 0, 0, 0, 0]], [1], [1])


def test_loss_includes_first_position_in_mixed_batch(model_and_transform):
    check_loss(
        model_and_transform,
        [[1, 0, 0, 0, 0], [2, 3, 4, 0, 0]],
        [1, 3],
        [1, 4],
    )


def test_loss_ignores_padding_with_later_positions(model_and_transform):
    check_loss(
        model_and_transform,
        [[1, 2, 0, 0, 0], [2, 3, 4, 0, 0]],
        [2, 3],
        [2, 4],
    )


def test_prediction_keeps_history_when_mask_fits(model_and_transform):
    model, _, _ = model_and_transform
    model.eval()
    sequences = torch.tensor([[1, 0, 0, 0, 0], [2, 3, 4, 5, 0], [1, 2, 3, 4, 5]])
    lengths = torch.tensor([1, 4, 5])
    items = torch.tensor([2, 1, 3])
    interaction = Interaction(
        {model.ITEM_SEQ: sequences, model.ITEM_SEQ_LEN: lengths, model.ITEM_ID: items}
    )

    # Only the full sequence needs to drop its oldest item to fit the mask.
    mask = model.mask_token
    masked = torch.tensor([[1, mask, 0, 0, 0], [2, 3, 4, 5, mask], [2, 3, 4, 5, mask]])
    output = model(masked)[torch.arange(3), [1, 4, 4]]
    expected = (
        output @ model.item_embedding.weight[: model.n_items].T + model.output_bias
    )
    torch.testing.assert_close(model.full_sort_predict(interaction), expected)
    torch.testing.assert_close(
        model.predict(interaction), expected[torch.arange(3), items]
    )


def test_reconstruct_test_data_with_column_lengths(model_and_transform):
    model, _, _ = model_and_transform
    sequences = torch.tensor([[1, 0], [2, 3]], dtype=torch.int16)
    lengths = torch.tensor([[1], [2]])
    expected = torch.tensor([[1, model.mask_token], [3, model.mask_token]])
    torch.testing.assert_close(
        model.reconstruct_test_data(sequences, lengths), expected
    )

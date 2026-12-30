"""STAMP session memory must not depend on right padding."""

from unittest.mock import Mock

import pytest
import torch

from recbole.config import Config
from recbole.model.sequential_recommender.stamp import STAMP


@pytest.mark.parametrize("loss_type", ["CE", "BPR"])
@torch.no_grad()
def test_stamp_ignores_right_padding(loss_type):
    config = Config(
        model="STAMP",
        dataset="ml-100k",
        config_dict={
            "use_gpu": False,
            "embedding_size": 4,
            "train_neg_sample_args": None,
            "loss_type": loss_type,
        },
    )
    dataset = Mock()
    dataset.num.return_value = 5
    model = STAMP(config, dataset).eval()
    for parameter in model.parameters():
        parameter.fill_(0.1)
    # The padding row need not be zero, e.g. after a CE update.
    model.item_embedding.weight[0].fill_(1.0)
    histories = torch.tensor([[1, 2, 0, 0], [3, 0, 0, 0]])
    lengths = torch.tensor([2, 1])

    padded = model(histories, lengths)
    for row, length in enumerate(lengths.tolist()):
        unpadded = model(histories[row : row + 1, :length], lengths[row : row + 1])
        torch.testing.assert_close(padded[row], unpadded[0])

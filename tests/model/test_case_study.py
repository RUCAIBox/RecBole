"""Sequential case studies can have more than one history per user."""

from types import SimpleNamespace

import pytest
import torch

from recbole.data.interaction import Interaction
from recbole.utils.case_study import full_sort_scores, full_sort_topk


class HistoryDataset:
    uid_field = "user_id"
    time_field = "timestamp"
    item_num = 5

    def __init__(self):
        self.inter_feat = Interaction(
            {
                "user_id": torch.tensor([1, 2, 1, 2]),
                "timestamp": torch.tensor([20, 30, 10, 30]),
                "last_item": torch.tensor([1, 2, 3, 4]),
            }
        )

    def __getitem__(self, index):
        return self.inter_feat[index]

    def get_item_feature(self):
        return Interaction({"item_id": torch.arange(self.item_num)})


class RepeatLastItem(torch.nn.Module):
    def full_sort_predict(self, interaction):
        return torch.nn.functional.one_hot(interaction["last_item"], 5).float()

    def predict(self, interaction):
        return (interaction["last_item"] == interaction["item_id"]).float()


@pytest.fixture
def loader():
    return SimpleNamespace(
        dataset=HistoryDataset(),
        is_sequential=True,
        transform=lambda dataset, interaction: interaction,
    )


def test_latest_history_respects_request_order_and_time_ties(loader):
    model = RepeatLastItem()
    _, all_items = full_sort_topk([2, 1], model, loader, k=1)
    assert all_items.flatten().tolist() == [2, 4, 1, 3]
    _, latest = full_sort_topk([2, 1, 2], model, loader, k=1, latest_only=True)
    assert latest.flatten().tolist() == [4, 1, 4]


def test_pointwise_fallback_scores_every_history(loader):
    class Pointwise(RepeatLastItem):
        def full_sort_predict(self, interaction):
            raise NotImplementedError

    expected = full_sort_scores([2, 1], RepeatLastItem(), loader)
    actual = full_sort_scores([2, 1], Pointwise(), loader)
    torch.testing.assert_close(actual, expected)


def test_latest_history_requires_a_match_and_timestamps(loader):
    with pytest.raises(ValueError, match="user"):
        full_sort_scores([2, 3], RepeatLastItem(), loader, latest_only=True)
    loader.dataset.inter_feat["timestamp"] = torch.tensor([20, 30, 10, float("nan")])
    with pytest.raises(ValueError, match="finite"):
        full_sort_scores([1], RepeatLastItem(), loader, latest_only=True)
    del loader.dataset.inter_feat["timestamp"]
    with pytest.raises(ValueError, match="TIME_FIELD"):
        full_sort_scores([1], RepeatLastItem(), loader, latest_only=True)

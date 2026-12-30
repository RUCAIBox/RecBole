# -*- coding: utf-8 -*-
"""Regression tests for the Pop baseline popularity counts."""

import unittest

import torch

from recbole.model.general_recommender.pop import Pop


class TinyDataset:
    def num(self, field):
        return 4 if field == "user_id" else 20


def make_model():
    config = dict(
        USER_ID_FIELD="user_id",
        ITEM_ID_FIELD="item_id",
        LABEL_FIELD="label",
        NEG_PREFIX="neg_",
        device="cpu",
    )
    return Pop(config, TinyDataset())


class TestPopPopularityCounts(unittest.TestCase):
    def test_negative_samples_do_not_count(self):
        model = make_model()
        # Positives: item 1 twice, item 2 once. Sampled negatives
        # (label 0) hit item 2 twice and item 3 once; counting them
        # would flip the top item from 1 to 2.
        interaction = {
            model.ITEM_ID: torch.tensor([1, 1, 2, 2, 2, 3]),
            model.LABEL: torch.tensor([1.0, 1.0, 1.0, 0.0, 0.0, 0.0]),
        }
        model.calculate_loss(interaction)
        self.assertEqual(model.item_cnt[1].item(), 2)
        self.assertEqual(model.item_cnt[2].item(), 1)
        self.assertEqual(model.item_cnt[3].item(), 0)

    def test_unlabeled_interactions_all_count(self):
        model = make_model()
        interaction = {model.ITEM_ID: torch.tensor([1, 1, 2])}
        model.calculate_loss(interaction)
        self.assertEqual(model.item_cnt[1].item(), 2)
        self.assertEqual(model.item_cnt[2].item(), 1)


if __name__ == "__main__":
    unittest.main()

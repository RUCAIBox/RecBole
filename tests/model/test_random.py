# -*- coding: utf-8 -*-
"""Regression tests for the Random baseline full-sort scores."""

import unittest
from unittest.mock import patch

import torch

from recbole.model.general_recommender.random import Random


class TinyDataset:
    def num(self, field):
        return 4 if field == "user_id" else 20


def make_model():
    config = dict(
        USER_ID_FIELD="user_id",
        ITEM_ID_FIELD="item_id",
        NEG_PREFIX="neg_",
        device="cpu",
        seed=2020,
    )
    return Random(config, TinyDataset())


class TestRandomFullSortPredict(unittest.TestCase):
    def test_users_in_batch_get_independent_scores(self):
        model = make_model()
        interaction = {model.USER_ID: torch.tensor([1, 2, 3])}
        scores = model.full_sort_predict(interaction).view(3, model.n_items)
        # A random baseline must rank items independently per user: two
        # users in the same batch sharing the exact same score vector
        # means the whole batch gets one identical ranking.
        self.assertFalse(torch.equal(scores[0], scores[1]))
        self.assertFalse(torch.equal(scores[0], scores[2]))
        self.assertFalse(torch.equal(scores[1], scores[2]))

    def test_scores_on_model_device(self):
        model = make_model()
        interaction = {model.USER_ID: torch.tensor([1, 2])}
        with patch.object(torch, "rand", wraps=torch.rand) as rand_spy:
            scores = model.full_sort_predict(interaction)
        self.assertEqual(scores.device, torch.device(model.device))
        self.assertEqual(scores.shape[0], 2 * model.n_items)
        # On CPU-only CI the device assertion above also passes on master,
        # so check the draw itself is asked for the model's device.
        self.assertEqual(rand_spy.call_args.kwargs.get("device"), model.device)


if __name__ == "__main__":
    unittest.main()

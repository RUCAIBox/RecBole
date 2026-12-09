"""Regression tests for the ENMF item Gram matrix optimization."""

import copy
import unittest
from unittest.mock import patch

import torch
from recbole.model.general_recommender.enmf import ENMF


class TinyDataset:
    def __init__(self, items, history_length=3):
        self.items = items
        self.history_length = history_length

    def num(self, field):
        return 6 if field == "user_id" else self.items

    def history_item_matrix(self):
        history = torch.tensor(
            [[0, 0, 0], [1, 2, 0], [2, 3, 4], [4, 1, 0], [3, 0, 0], [1, 4, 0]]
        )
        history = history[:, : self.history_length]
        return history, torch.ones_like(history), history.count_nonzero(dim=1)


def reference_loss(model, interaction):
    user = interaction[model.USER_ID]
    pos_score = model.forward(user)
    weight = model.item_embedding.weight
    item_sum = torch.bmm(weight.unsqueeze(2), weight.unsqueeze(1)).sum(dim=0)
    batch = model.user_embedding(user)
    user_sum = torch.bmm(batch.unsqueeze(2), batch.unsqueeze(1)).sum(dim=0)
    h_sum = model.H_i.weight.t() @ model.H_i.weight
    return (
        model.negative_weight * torch.sum(item_sum * user_sum * h_sum)
        + torch.sum((1 - model.negative_weight) * pos_score.square() - 2 * pos_score)
        + model.reg_loss()
    )


class TestENMFLoss(unittest.TestCase):
    def compare(
        self,
        items,
        dim,
        seed,
        dtype,
        dropout,
        users=(1, 2, 1, 4, 5),
        history_length=3,
        device="cpu",
        negative_weight=0.5,
    ):
        torch.manual_seed(seed)
        config = dict(
            USER_ID_FIELD="user_id",
            ITEM_ID_FIELD="item_id",
            NEG_PREFIX="neg_",
            device=device,
            embedding_size=dim,
            dropout_prob=dropout,
            reg_weight=0.01,
            negative_weight=negative_weight,
        )
        original = ENMF(config, TinyDataset(items, history_length)).to(
            device=device, dtype=dtype
        )
        candidate = copy.deepcopy(original)
        interaction = {"user_id": torch.tensor(users, device=device)}
        rng = torch.get_rng_state()
        cuda_rng = torch.cuda.get_rng_state_all() if device == "cuda" else None
        expected = reference_loss(original, interaction)
        expected.backward()
        torch.set_rng_state(rng)
        if cuda_rng is not None:
            torch.cuda.set_rng_state_all(cuda_rng)
        actual = candidate.calculate_loss(interaction)
        actual.backward()
        tolerance = (
            dict(rtol=1e-8, atol=1e-10)
            if dtype == torch.float64
            else dict(rtol=1e-4, atol=1e-5)
        )
        torch.testing.assert_close(actual, expected, **tolerance)
        for (name, left), (_, right) in zip(
            original.named_parameters(), candidate.named_parameters()
        ):
            self.assertIsNotNone(left.grad, name)
            self.assertIsNotNone(right.grad, name)
            torch.testing.assert_close(right.grad, left.grad, msg=name, **tolerance)
        for model in (original, candidate):
            torch.optim.Adam(model.parameters(), lr=1e-3).step()
        for (name, left), (_, right) in zip(
            original.named_parameters(), candidate.named_parameters()
        ):
            torch.testing.assert_close(right, left, msg=name, **tolerance)

    def test_unit_dimensions(self):
        for dim in (1, 16, 64, 256):
            for users in ((1,), (1, 1, 2)):
                for dropout in (0.0, 0.7):
                    with self.subTest(dim=dim, users=users, dropout=dropout):
                        self.compare(
                            7,
                            dim,
                            20261202,
                            torch.float64,
                            dropout,
                            users=users,
                            history_length=1,
                        )

    def test_catalogue_scale(self):
        for negative_weight in (0.001, 1.0):
            with self.subTest(negative_weight=negative_weight):
                self.compare(
                    10000,
                    64,
                    20261202,
                    torch.float32,
                    0.7,
                    negative_weight=negative_weight,
                )

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_cuda_loss_gradients_and_update(self):
        for dim in (1, 16, 64, 256):
            for dtype in (torch.float32, torch.float64):
                for dropout in (0.0, 0.7):
                    with self.subTest(dim=dim, dtype=dtype, dropout=dropout):
                        self.compare(257, dim, 42, dtype, dropout, device="cuda")

    def test_loss_and_gradients(self):
        for seed in (0, 17, 42):
            for items, dim in ((7, 3), (31, 8), (257, 17)):
                for dtype in (torch.float32, torch.float64):
                    for dropout in (0.0, 0.3):
                        with self.subTest(
                            seed=seed,
                            items=items,
                            dim=dim,
                            dtype=dtype,
                            dropout=dropout,
                        ):
                            self.compare(items, dim, seed, dtype, dropout)

    def test_detects_perturbed_loss(self):
        real_loss = ENMF.calculate_loss

        def broken(model, interaction):
            return real_loss(model, interaction) * 1.01

        with patch.object(ENMF, "calculate_loss", broken):
            with self.assertRaises(AssertionError):
                self.compare(31, 8, 42, torch.float64, 0.0)

    def test_detects_changed_gradient_with_same_loss(self):
        real_loss = ENMF.calculate_loss

        def broken(model, interaction):
            weight_sum = model.item_embedding.weight.sum()
            return real_loss(model, interaction) + (weight_sum - weight_sum.detach())

        with patch.object(ENMF, "calculate_loss", broken):
            with self.assertRaises(AssertionError):
                self.compare(31, 8, 42, torch.float64, 0.0)


if __name__ == "__main__":
    unittest.main()

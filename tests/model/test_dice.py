"""Regression tests for the learnable alpha of the Dice activation."""

import os
import unittest

import torch

from recbole.config import Config
from recbole.data import create_dataset, data_preparation
from recbole.model.layers import Dice
from recbole.utils import get_model

current_path = os.path.dirname(os.path.realpath(__file__))
config_file_list = [os.path.join(current_path, "test_model.yaml")]


class TestDice(unittest.TestCase):
    def test_forward_uses_alpha_for_each_channel(self):
        dice = Dice(2)
        score = torch.tensor([[-1.0, -1.0], [2.0, 2.0]])
        p = torch.sigmoid(score)

        torch.testing.assert_close(dice(score), p * score)

        dice.load_state_dict({"alpha": torch.tensor([0.0, 0.5])})
        expected = p * score + (1 - p) * torch.tensor([0.0, 0.5]) * score
        torch.testing.assert_close(dice(score), expected)

    def test_alpha_is_trained_with_the_model(self):
        for model_name in ["DIN", "DIEN"]:
            with self.subTest(model=model_name):
                config = Config(model=model_name, config_file_list=config_file_list)
                dataset = create_dataset(config)
                train_data, _, _ = data_preparation(config, dataset)
                model = get_model(model_name)(config, train_data.dataset)
                model = model.to(config["device"])
                dices = [m for m in model.modules() if isinstance(m, Dice)]
                self.assertTrue(dices)

                optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
                loss = model.calculate_loss(next(iter(train_data)).to(config["device"]))
                loss.backward()
                optimizer.step()

                for dice in dices:
                    self.assertTrue(torch.any(dice.alpha != 0))


if __name__ == "__main__":
    unittest.main()

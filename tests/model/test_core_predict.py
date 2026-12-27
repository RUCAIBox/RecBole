"""Regression test for the item normalization in CORE.predict."""

import os
import unittest

import torch

from recbole.config import Config
from recbole.data import create_dataset, data_preparation
from recbole.model.sequential_recommender.core import CORE

current_path = os.path.dirname(os.path.realpath(__file__))
config_file_list = [os.path.join(current_path, "test_model.yaml")]


class TestCOREPredict(unittest.TestCase):
    def test_predict_agrees_with_full_sort_predict(self):
        for dnn_type in ["trm", "ave"]:
            with self.subTest(dnn_type=dnn_type):
                config = Config(
                    model="CORE",
                    config_file_list=config_file_list,
                    config_dict={"train_neg_sample_args": None, "dnn_type": dnn_type},
                )
                dataset = create_dataset(config)
                train_data, _, test_data = data_preparation(config, dataset)
                model = CORE(config, train_data.dataset).eval()
                interaction = next(iter(test_data))[0]

                scores = model.predict(interaction)
                all_scores = model.full_sort_predict(interaction)
                items = interaction[model.ITEM_ID]
                torch.testing.assert_close(
                    scores, all_scores[torch.arange(len(items)), items]
                )


if __name__ == "__main__":
    unittest.main()

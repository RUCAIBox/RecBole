"""Tests for the semantic positives of FEARec."""

import os
import random
import unittest

import torch

from recbole.config import Config
from recbole.data import create_dataset, data_preparation
from recbole.model.sequential_recommender.fearec import FEARec

current_path = os.path.dirname(os.path.realpath(__file__))
config_file_list = [os.path.join(current_path, "test_model.yaml")]


class TestFEARec(unittest.TestCase):
    def setUp(self):
        config = Config(
            model="FEARec",
            config_file_list=config_file_list,
            config_dict={"train_neg_sample_args": None, "use_gpu": False},
        )
        self.train_data, _, _ = data_preparation(config, create_dataset(config))
        self.dataset = self.train_data.dataset
        self.model = FEARec(config, self.dataset)

    def test_same_item_index(self):
        items = self.dataset.inter_feat[self.model.ITEM_ID]
        index = self.model.same_item_index
        self.assertEqual(set(index), set(items.tolist()))
        for item_id, rows in index.items():
            self.assertEqual(rows.tolist(), torch.where(items == item_id)[0].tolist())

    def test_semantic_positives(self):
        model, inter_feat = self.model, self.dataset.inter_feat
        interaction = next(iter(self.train_data))
        random.seed(0)
        model.calculate_loss(interaction)
        random.seed(0)

        for i, item_id in enumerate(interaction[model.ITEM_ID].tolist()):
            # Draw without replacement until the sequence differs from the current one.
            rows = torch.where(inter_feat[model.ITEM_ID] == item_id)[0].tolist()
            while True:
                row = random.choice(rows)
                rows.remove(row)
                seq = inter_feat[model.ITEM_SEQ][row]
                if not torch.equal(seq, interaction[model.ITEM_SEQ][i]) or not rows:
                    break
            self.assertTrue(torch.equal(interaction["sem_aug"][i], seq))
            self.assertEqual(
                interaction["sem_aug_lengths"][i], inter_feat[model.ITEM_SEQ_LEN][row]
            )


if __name__ == "__main__":
    unittest.main()

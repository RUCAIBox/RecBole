"""Regression tests for evaluating the best checkpoint of models that cache embeddings."""

import copy
import os
import tempfile
import unittest

import torch

from recbole.config import Config
from recbole.data import create_dataset, data_preparation
from recbole.data.interaction import Interaction
from recbole.utils import get_model, get_trainer, init_seed

current_path = os.path.dirname(os.path.realpath(__file__))
config_file_list = [os.path.join(current_path, "test_model.yaml")]


class TestLoadBestModel(unittest.TestCase):
    def check(self, model_name):
        with tempfile.TemporaryDirectory() as checkpoint_dir:
            config = Config(
                model=model_name,
                config_file_list=config_file_list,
                config_dict={
                    "checkpoint_dir": checkpoint_dir,
                    "learning_rate": 0.05,
                    "use_gpu": False,
                },
            )
            init_seed(config["seed"], config["reproducibility"])
            dataset = create_dataset(config)
            train_data, valid_data, test_data = data_preparation(config, dataset)
            model = get_model(model_name)(config, train_data._dataset)
            trainer = get_trainer(config["MODEL_TYPE"], model_name)(config, model)

            # save a checkpoint, then go on training for an epoch that is not the best one
            trainer.fit(train_data, valid_data, saved=True, verbose=False)
            best_state = copy.deepcopy(model.state_dict())
            trainer._train_epoch(train_data, 1)
            trainer._valid_epoch(valid_data)

            trainer.evaluate(test_data, load_best_model=True)
            user = Interaction({"user_id": torch.arange(1, dataset.user_num)})
            with torch.no_grad():
                scores = model.full_sort_predict(user)
                expected_model = get_model(model_name)(config, train_data._dataset)
                expected_model.load_state_dict(best_state)
                expected_model.eval()
                expected = expected_model.full_sort_predict(user)
            torch.testing.assert_close(scores, expected)

    def test_lightgcn(self):
        self.check("LightGCN")

    def test_kgin(self):
        self.check("KGIN")

    def test_mcclk(self):
        self.check("MCCLK")


if __name__ == "__main__":
    unittest.main()

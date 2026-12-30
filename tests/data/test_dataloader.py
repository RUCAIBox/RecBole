# -*- coding: utf-8 -*-
# @Time   : 2021/1/5
# @Author : Yushuo Chen
# @Email  : chenyushuo@ruc.edu.cn

# UPDATE
# @Time    :   2020/1/5, 2021/7/1, 2021/7/19
# @Author  :   Yushuo Chen, Xingyu Pan, Zhichao Feng
# @email   :   chenyushuo@ruc.edu.cn, xy_pan@foxmail.com, fzcbupt@gmail.com

import logging
import os

import pytest
import torch
from recbole.data.dataloader.general_dataloader import (
    NegSampleEvalDataLoader,
    FullSortEvalDataLoader,
)

from recbole.config import Config
from recbole.data import create_dataset, data_preparation
from recbole.data.utils import load_split_dataloaders
from recbole.utils import init_seed

current_path = os.path.dirname(os.path.realpath(__file__))


def new_dataloader(config_dict=None, config_file_list=None):
    config = Config(config_dict=config_dict, config_file_list=config_file_list)
    init_seed(config["seed"], config["reproducibility"])
    logging.basicConfig(level=logging.ERROR)
    dataset = create_dataset(config)
    return data_preparation(config, dataset)


class TestGeneralDataloader:
    @pytest.mark.parametrize("cache", ["dataset", "dataloaders"])
    def test_cached_data_uses_current_split(self, tmp_path, cache):
        args = {
            "model": "BPR",
            "dataset": "general_dataloader",
            "data_path": current_path,
            "load_col": None,
            "checkpoint_dir": str(tmp_path),
            "use_gpu": False,
        }
        old_config = Config(config_dict={**args, "save_dataset": cache == "dataset"})
        dataset = create_dataset(old_config)
        args["eval_args"] = {"order": "TO", "split": {"RS": [0.6, 0.2, 0.2]}}
        if cache == "dataloaders":
            # Older versions saved loaders with the new config but the old split.
            config = Config(config_dict={**args, "save_dataloaders": True})
            data_preparation(config, dataset)

        loaders = new_dataloader(config_dict=args)
        assert [len(loader.dataset) for loader in loaders] == [30, 10, 10]
        test_items = loaders[2].dataset.inter_feat["item_id"].tolist()
        assert sorted(test_items) == list(range(41, 51))

    @pytest.mark.parametrize(
        "settings",
        [
            {"kg_reverse_r": True},
            {"entity_kg_num_interval": "[2,inf)"},
            {"relation_kg_num_interval": "[2,inf)"},
        ],
    )
    def test_cached_dataset_uses_current_kg_settings(self, tmp_path, settings):
        args = {
            "model": "KGAT",
            "dataset": "kg_filter_by_triple_num",
            "data_path": current_path,
            "load_col": None,
            "checkpoint_dir": str(tmp_path),
            "use_gpu": False,
        }
        saved = create_dataset(Config(config_dict={**args, "save_dataset": True}))
        fresh_args = {**args, **settings, "checkpoint_dir": str(tmp_path / "fresh")}
        fresh = create_dataset(Config(config_dict=fresh_args))
        assert len(fresh.kg_feat) != len(saved.kg_feat)

        dataset = create_dataset(Config(config_dict={**args, **settings}))
        assert len(dataset.kg_feat) == len(fresh.kg_feat)
        assert dataset.relation_num == fresh.relation_num

    @pytest.mark.parametrize(
        "settings",
        [
            {"numerical_features": ["rating"]},
            {
                "numerical_features": ["rating", "star"],
                "discretization": {"rating": {"method": "ED", "bucket": 3}},
            },
        ],
    )
    def test_cached_dataset_uses_current_numerical_settings(self, tmp_path, settings):
        args = {
            "model": "FM",
            "dataset": "normalize",
            "data_path": current_path,
            "load_col": None,
            "checkpoint_dir": str(tmp_path),
            "use_gpu": False,
            "numerical_features": ["rating", "star"],
        }
        create_dataset(Config(config_dict={**args, "save_dataset": True}))
        fresh_args = {**args, **settings, "checkpoint_dir": str(tmp_path / "fresh")}
        fresh = create_dataset(Config(config_dict=fresh_args))

        # Unchanged settings still use the saved dataset.
        config = Config(config_dict=args)
        assert create_dataset(config).config is not config

        dataset = create_dataset(Config(config_dict={**args, **settings}))
        for field in ["rating", "star"]:
            values = fresh.inter_feat[field].tolist()
            assert dataset.inter_feat[field].tolist() == values
        assert dataset.field2bucketnum == fresh.field2bucketnum

    def test_cached_dataloaders_use_current_loader_settings(self, tmp_path):
        args = {
            "model": "BPR",
            "dataset": "general_dataloader",
            "data_path": current_path,
            "load_col": None,
            "checkpoint_dir": str(tmp_path),
            "use_gpu": False,
            "eval_args": {"split": {"RS": [0.8, 0.1, 0.1]}, "order": "TO"},
            "train_batch_size": 40,
            "eval_batch_size": 100,
        }
        new_dataloader(config_dict={**args, "save_dataloaders": True})

        # Unchanged settings still use the saved loaders.
        config = Config(config_dict=args)
        assert load_split_dataloaders(config) is not None

        train_data, _, _ = new_dataloader(config_dict={**args, "train_batch_size": 10})
        assert [len(batch) for batch in train_data] == [10] * 4

        # One full ranking batch holds eval_batch_size // item_num users.
        eval_args = {**args, "eval_batch_size": 1000}
        _, valid_data, _ = new_dataloader(config_dict=eval_args)
        assert valid_data.batch_sampler.batch_size == valid_data.step

        train_data, _, _ = new_dataloader(config_dict={**args, "shuffle": False})
        items = torch.cat([batch["item_id"] for batch in train_data])
        assert items.tolist() == list(range(1, 41))

        neg_sample_args = {
            "distribution": "popularity",
            "sample_num": 1,
            "alpha": 0.5,
            "dynamic": False,
            "candidate_num": 0,
        }
        train_data, _, _ = new_dataloader(
            config_dict={**args, "train_neg_sample_args": neg_sample_args}
        )
        assert train_data._sampler.distribution == "popularity"
        assert train_data._sampler.alpha == 0.5

    def test_general_dataloader(self):
        train_batch_size = 6
        eval_batch_size = 2
        config_dict = {
            "model": "BPR",
            "dataset": "general_dataloader",
            "data_path": current_path,
            "load_col": None,
            "eval_args": {
                "split": {"RS": [0.8, 0.1, 0.1]},
                "order": "TO",
                "mode": "labeled",
            },
            "train_neg_sample_args": None,
            "train_batch_size": train_batch_size,
            "eval_batch_size": eval_batch_size,
            "shuffle": False,
        }
        train_data, valid_data, test_data = new_dataloader(config_dict=config_dict)

        def check_dataloader(data, item_list, batch_size, train=False):
            data.shuffle = False
            pr = 0
            for batch_data in data:
                batch_item_list = item_list[pr : pr + batch_size]
                if train:
                    user_df = batch_data
                else:
                    user_df = batch_data[0]
                assert (user_df["item_id"].numpy() == batch_item_list).all()
                pr += batch_size

        check_dataloader(train_data, list(range(1, 41)), train_batch_size, True)
        check_dataloader(valid_data, list(range(41, 46)), eval_batch_size)
        check_dataloader(test_data, list(range(46, 51)), eval_batch_size)

    def test_general_neg_sample_dataloader_in_pair_wise(self):
        train_batch_size = 6
        eval_batch_size = 100
        config_dict = {
            "model": "BPR",
            "dataset": "general_dataloader",
            "data_path": current_path,
            "load_col": None,
            "train_neg_sample_args": {"distribution": "uniform", "sample_num": 1},
            "eval_args": {
                "split": {"RS": [0.8, 0.1, 0.1]},
                "order": "TO",
                "mode": "full",
            },
            "train_batch_size": train_batch_size,
            "eval_batch_size": eval_batch_size,
            "shuffle": False,
        }
        train_data, valid_data, test_data = new_dataloader(config_dict=config_dict)

        train_data.shuffle = False
        train_item_list = list(range(1, 41))
        pr = 0
        for batch_data in train_data:
            batch_item_list = train_item_list[pr : pr + train_batch_size]
            assert (batch_data["item_id"].numpy() == batch_item_list).all()
            assert (batch_data["item_id"] == batch_data["price"]).all()
            assert (40 < batch_data["neg_item_id"]).all()
            assert (batch_data["neg_item_id"] <= 100).all()
            assert (batch_data["neg_item_id"] == batch_data["neg_price"]).all()
            pr += train_batch_size

    def test_general_neg_sample_dataloader_in_point_wise(self):
        train_batch_size = 6
        eval_batch_size = 100
        config_dict = {
            "model": "DMF",
            "dataset": "general_dataloader",
            "data_path": current_path,
            "load_col": None,
            "train_neg_sample_args": {"distribution": "uniform", "sample_num": 1},
            "eval_args": {
                "split": {"RS": [0.8, 0.1, 0.1]},
                "order": "TO",
                "mode": "full",
            },
            "train_batch_size": train_batch_size,
            "eval_batch_size": eval_batch_size,
            "shuffle": False,
        }
        train_data, valid_data, test_data = new_dataloader(config_dict=config_dict)

        train_data.shuffle = False
        train_item_list = list(range(1, 41))
        pr = 0
        for batch_data in train_data:
            step = len(batch_data) // 2
            batch_item_list = train_item_list[pr : pr + step]
            assert (batch_data["item_id"][:step].numpy() == batch_item_list).all()
            assert (40 < batch_data["item_id"][step:]).all()
            assert (batch_data["item_id"][step:] <= 100).all()
            assert (batch_data["item_id"] == batch_data["price"]).all()
            pr += step

    def test_general_full_dataloader(self):
        train_batch_size = 6
        eval_batch_size = 100
        config_dict = {
            "model": "BPR",
            "dataset": "general_full_dataloader",
            "data_path": current_path,
            "load_col": None,
            "train_neg_sample_args": {"distribution": "uniform", "sample_num": 1},
            "eval_args": {
                "split": {"RS": [0.8, 0.1, 0.1]},
                "order": "TO",
                "mode": "full",
            },
            "train_batch_size": train_batch_size,
            "eval_batch_size": eval_batch_size,
        }
        train_data, valid_data, test_data = new_dataloader(config_dict=config_dict)

        def check_result(data, result):
            assert len(data) == len(result)
            for i, batch_data in enumerate(data):
                user_df, history_index, positive_u, positive_i = batch_data
                history_row, history_col = history_index
                assert len(user_df) == result[i]["len_user_df"]
                assert (
                    user_df["user_id"].numpy() == result[i]["user_df_user_id"]
                ).all()
                assert len(history_row) == len(history_col) == result[i]["history_len"]
                assert (history_row.numpy() == result[i]["history_row"]).all()
                assert (history_col.numpy() == result[i]["history_col"]).all()
                assert (positive_u.numpy() == result[i]["positive_u"]).all()
                assert (positive_i.numpy() == result[i]["positive_i"]).all()

        valid_result = [
            {
                "len_user_df": 1,
                "user_df_user_id": [1],
                "history_len": 40,
                "history_row": 0,
                "history_col": list(range(1, 41)),
                "positive_u": [0, 0, 0, 0, 0],
                "positive_i": [41, 42, 43, 44, 45],
            },
            {
                "len_user_df": 1,
                "user_df_user_id": [2],
                "history_len": 37,
                "history_row": 0,
                "history_col": list(range(1, 38)),
                "positive_u": [0, 0, 0, 0, 0],
                "positive_i": [38, 39, 40, 41, 42],
            },
            {
                "len_user_df": 1,
                "user_df_user_id": [3],
                "history_len": 0,
                "history_row": [],
                "history_col": [],
                "positive_u": [0],
                "positive_i": [1],
            },
        ]
        check_result(valid_data, valid_result)

        test_result = [
            {
                "len_user_df": 1,
                "user_df_user_id": [1],
                "history_len": 45,
                "history_row": 0,
                "history_col": list(range(1, 46)),
                "positive_u": [0, 0, 0, 0, 0],
                "positive_i": [46, 47, 48, 49, 50],
            },
            {
                "len_user_df": 1,
                "user_df_user_id": [2],
                "history_len": 37,
                "history_row": 0,
                "history_col": list(range(1, 36)) + [41, 42],
                "positive_u": [0, 0, 0, 0, 0],
                "positive_i": [36, 37, 38, 39, 40],
            },
            {
                "len_user_df": 1,
                "user_df_user_id": [3],
                "history_len": 0,
                "history_row": [],
                "history_col": [],
                "positive_u": [0],
                "positive_i": [1],
            },
        ]
        check_result(test_data, test_result)

    def test_general_uni100_dataloader_with_batch_size_in_101(self):
        train_batch_size = 6
        eval_batch_size = 101
        config_dict = {
            "model": "BPR",
            "dataset": "general_uni100_dataloader",
            "data_path": current_path,
            "load_col": None,
            "train_neg_sample_args": {"distribution": "uniform", "sample_num": 1},
            "eval_args": {
                "split": {"RS": [0.8, 0.1, 0.1]},
                "order": "TO",
                "mode": "uni100",
            },
            "train_batch_size": train_batch_size,
            "eval_batch_size": eval_batch_size,
        }
        train_data, valid_data, test_data = new_dataloader(config_dict=config_dict)

        def check_result(data, result):
            assert data._batch_size == 202
            assert len(data) == len(result)
            for i, batch_data in enumerate(data):
                user_df, row_idx, positive_u, positive_i = batch_data
                assert result[i]["item_id_check"](user_df["item_id"])
                assert (row_idx.numpy() == result[i]["row_idx"]).all()
                assert (positive_u.numpy() == result[i]["positive_u"]).all()
                assert (positive_i.numpy() == result[i]["positive_i"]).all()

        valid_result = [
            {
                "item_id_check": lambda data: data[0] == 9
                and (8 < data[1:]).all()
                and (data[1:] <= 100).all(),
                "row_idx": [0] * 101,
                "positive_u": [0],
                "positive_i": [9],
            },
            {
                "item_id_check": lambda data: data[0] == 1 and (data[1:] != 1).all(),
                "row_idx": [0] * 101,
                "positive_u": [0],
                "positive_i": [1],
            },
            {
                "item_id_check": lambda data: (data[0:2].numpy() == [17, 18]).all()
                and (16 < data[2:]).all()
                and (data[2:] <= 100).all(),
                "row_idx": [0] * 202,
                "positive_u": [0, 0],
                "positive_i": [17, 18],
            },
        ]
        check_result(valid_data, valid_result)

        test_result = [
            {
                "item_id_check": lambda data: data[0] == 10
                and (9 < data[1:]).all()
                and (data[1:] <= 100).all(),
                "row_idx": [0] * 101,
                "positive_u": [0],
                "positive_i": [10],
            },
            {
                "item_id_check": lambda data: data[0] == 1 and (data[1:] != 1).all(),
                "row_idx": [0] * 101,
                "positive_u": [0],
                "positive_i": [1],
            },
            {
                "item_id_check": lambda data: (data[0:2].numpy() == [19, 20]).all()
                and (18 < data[2:]).all()
                and (data[2:] <= 100).all(),
                "row_idx": [0] * 202,
                "positive_u": [0, 0],
                "positive_i": [19, 20],
            },
        ]
        check_result(test_data, test_result)

    def test_general_uni100_dataloader_with_batch_size_in_303(self):
        train_batch_size = 6
        eval_batch_size = 303
        config_dict = {
            "model": "BPR",
            "dataset": "general_uni100_dataloader",
            "data_path": current_path,
            "load_col": None,
            "train_neg_sample_args": {"distribution": "uniform", "sample_num": 1},
            "eval_args": {
                "split": {"RS": [0.8, 0.1, 0.1]},
                "order": "TO",
                "mode": "uni100",
            },
            "train_batch_size": train_batch_size,
            "eval_batch_size": eval_batch_size,
        }
        train_data, valid_data, test_data = new_dataloader(config_dict=config_dict)

        def check_result(data, result):
            assert data._batch_size == 303
            assert len(data) == len(result)
            for i, batch_data in enumerate(data):
                user_df, row_idx, positive_u, positive_i = batch_data
                assert result[i]["item_id_check"](user_df["item_id"])
                assert (row_idx.numpy() == result[i]["row_idx"]).all()
                assert (positive_u.numpy() == result[i]["positive_u"]).all()
                assert (positive_i.numpy() == result[i]["positive_i"]).all()

        valid_result = [
            {
                "item_id_check": lambda data: data[0] == 9
                and (8 < data[1:101]).all()
                and (data[1:101] <= 100).all()
                and data[101] == 1
                and (data[102:202] != 1).all(),
                "row_idx": [0] * 101 + [1] * 101,
                "positive_u": [0, 1],
                "positive_i": [9, 1],
            },
            {
                "item_id_check": lambda data: (data[0:2].numpy() == [17, 18]).all()
                and (16 < data[2:]).all()
                and (data[2:] <= 100).all(),
                "row_idx": [0] * 202,
                "positive_u": [0, 0],
                "positive_i": [17, 18],
            },
        ]
        check_result(valid_data, valid_result)

        test_result = [
            {
                "item_id_check": lambda data: data[0] == 10
                and (9 < data[1:101]).all()
                and (data[1:101] <= 100).all()
                and data[101] == 1
                and (data[102:202] != 1).all(),
                "row_idx": [0] * 101 + [1] * 101,
                "positive_u": [0, 1],
                "positive_i": [10, 1],
            },
            {
                "item_id_check": lambda data: (data[0:2].numpy() == [19, 20]).all()
                and (18 < data[2:]).all()
                and (data[2:] <= 100).all(),
                "row_idx": [0] * 202,
                "positive_u": [0, 0],
                "positive_i": [19, 20],
            },
        ]
        check_result(test_data, test_result)

    def test_general_diff_dataloaders_in_valid_test_phases(self):
        train_batch_size = 6
        eval_batch_size = 2
        config_dict = {
            "model": "BPR",
            "dataset": "general_dataloader",
            "data_path": current_path,
            "load_col": None,
            "eval_args": {
                "split": {"RS": [0.8, 0.1, 0.1]},
                "order": "TO",
                "mode": {"valid": "uni100", "test": "full"},
            },
            "train_neg_sample_args": None,
            "train_batch_size": train_batch_size,
            "eval_batch_size": eval_batch_size,
            "shuffle": False,
        }
        train_data, valid_data, test_data = new_dataloader(config_dict=config_dict)
        assert isinstance(valid_data, NegSampleEvalDataLoader)
        assert isinstance(test_data, FullSortEvalDataLoader)

    def test_general_diff_eval_neg_sample_args_in_valid_test_phases(self):
        train_batch_size = 6
        eval_batch_size = 2
        config_dict = {
            "model": "BPR",
            "dataset": "general_dataloader",
            "data_path": current_path,
            "load_col": None,
            "eval_args": {
                "split": {"RS": [0.8, 0.1, 0.1]},
                "order": "TO",
                "mode": {"valid": "uni100", "test": "pop200"},
            },
            "train_neg_sample_args": None,
            "train_batch_size": train_batch_size,
            "eval_batch_size": eval_batch_size,
            "shuffle": False,
        }
        train_data, valid_data, test_data = new_dataloader(config_dict=config_dict)
        assert isinstance(valid_data, NegSampleEvalDataLoader)
        assert isinstance(test_data, NegSampleEvalDataLoader)
        assert valid_data.neg_sample_args["distribution"] == "uniform"
        assert valid_data.neg_sample_args["sample_num"] == 100
        assert test_data.neg_sample_args["distribution"] == "popularity"
        assert test_data.neg_sample_args["sample_num"] == 200


if __name__ == "__main__":
    pytest.main()

# -*- coding: utf-8 -*-
# @Time   : 2021/1/3
# @Author : Yushuo Chen
# @Email  : chenyushuo@ruc.edu.cn

# UPDATE
# @Time    :   2020/1/3, 2021/7/1, 2021/7/11, 2022/7/10
# @Author  :   Yushuo Chen, Xingyu Pan, Yupeng Hou, Lanling Xu
# @email   :   chenyushuo@ruc.edu.cn, xy_pan@foxmail.com, houyupeng@ruc.edu.cn, xulanling_sherry@163.com

import logging
import os

import numpy as np
import pytest

from recbole.config import Config
from recbole.data import create_dataset
from recbole.utils import init_seed

current_path = os.path.dirname(os.path.realpath(__file__))


def new_dataset(config_dict=None, config_file_list=None):
    config = Config(config_dict=config_dict, config_file_list=config_file_list)
    init_seed(config["seed"], config["reproducibility"])
    logging.basicConfig(level=logging.ERROR)
    return create_dataset(config)


def split_dataset(config_dict=None, config_file_list=None):
    dataset = new_dataset(config_dict=config_dict, config_file_list=config_file_list)
    return dataset.build()


class TestDataset:
    def test_filter_nan_user_or_item(self):
        config_dict = {
            "model": "BPR",
            "dataset": "filter_nan_user_or_item",
            "data_path": current_path,
            "load_col": None,
        }
        dataset = new_dataset(config_dict=config_dict)
        assert len(dataset.inter_feat) == 1
        assert len(dataset.user_feat) == 3
        assert len(dataset.item_feat) == 3

    def test_filter_nan_user_or_item_with_non_contiguous_index(self):
        # Dropping rows without user_id leaves gaps in the index of inter_feat, and so does
        # dropping duplicated users in user_feat.
        config_dict = {
            "model": "BPR",
            "dataset": "filter_nan_non_contiguous_index",
            "data_path": current_path,
            "load_col": None,
        }
        dataset = new_dataset(config_dict=config_dict)
        inter_feat = dataset.inter_feat
        users = dataset.id2token("user_id", inter_feat["user_id"].values).tolist()
        items = dataset.id2token("item_id", inter_feat["item_id"].values).tolist()
        assert list(zip(users, items)) == [("u1", "i1"), ("u2", "i2"), ("u3", "i3")]
        assert inter_feat["timestamp"].tolist() == [2, 4, 5]
        assert dataset.field2id_token["user_id"].tolist() == ["[PAD]", "u1", "u2", "u3"]

    def test_remove_duplication_by_first(self):
        config_dict = {
            "model": "BPR",
            "dataset": "remove_duplication",
            "data_path": current_path,
            "load_col": None,
            "rm_dup_inter": "first",
        }
        dataset = new_dataset(config_dict=config_dict)
        assert dataset.inter_feat[dataset.time_field][0] == 0

    def test_remove_duplication_by_last(self):
        config_dict = {
            "model": "BPR",
            "dataset": "remove_duplication",
            "data_path": current_path,
            "load_col": None,
            "rm_dup_inter": "last",
        }
        dataset = new_dataset(config_dict=config_dict)
        assert dataset.inter_feat[dataset.time_field][0] == 2

    def test_filter_by_field_value_with_lowest_val(self):
        config_dict = {
            "model": "BPR",
            "dataset": "filter_by_field_value",
            "data_path": current_path,
            "load_col": None,
            "val_interval": {
                "timestamp": "[4,inf)",
            },
        }
        dataset = new_dataset(config_dict=config_dict)
        assert len(dataset.inter_feat) == 6

    def test_filter_by_field_value_with_highest_val(self):
        config_dict = {
            "model": "BPR",
            "dataset": "filter_by_field_value",
            "data_path": current_path,
            "load_col": None,
            "val_interval": {
                "timestamp": "(-inf,4]",
            },
        }
        dataset = new_dataset(config_dict=config_dict)
        assert len(dataset.inter_feat) == 5

    def test_filter_by_field_value_with_equal_val(self):
        config_dict = {
            "model": "BPR",
            "dataset": "filter_by_field_value",
            "data_path": current_path,
            "load_col": None,
            "val_interval": {
                "rating": "[0,0]",
            },
        }
        dataset = new_dataset(config_dict=config_dict)
        assert len(dataset.inter_feat) == 3

    def test_filter_by_field_value_with_not_equal_val(self):
        config_dict = {
            "model": "BPR",
            "dataset": "filter_by_field_value",
            "data_path": current_path,
            "load_col": None,
            "val_interval": {
                "rating": "(-inf,4);(4,inf)",
            },
        }
        dataset = new_dataset(config_dict=config_dict)
        assert len(dataset.inter_feat) == 9

    def test_filter_by_field_value_in_same_field(self):
        config_dict = {
            "model": "BPR",
            "dataset": "filter_by_field_value",
            "data_path": current_path,
            "load_col": None,
            "val_interval": {
                "timestamp": "[3,8]",
            },
        }
        dataset = new_dataset(config_dict=config_dict)
        assert len(dataset.inter_feat) == 6

    def test_filter_by_field_value_in_different_field(self):
        config_dict = {
            "model": "BPR",
            "dataset": "filter_by_field_value",
            "data_path": current_path,
            "load_col": None,
            "val_interval": {
                "timestamp": "[3,8]",
                "rating": "(-inf,4);(4,inf)",
            },
        }
        dataset = new_dataset(config_dict=config_dict)
        assert len(dataset.inter_feat) == 5

    def test_filter_inter_by_user_or_item_is_true(self):
        config_dict = {
            "model": "BPR",
            "dataset": "filter_inter_by_user_or_item",
            "data_path": current_path,
            "load_col": None,
            "filter_inter_by_user_or_item": True,
        }
        dataset = new_dataset(config_dict=config_dict)
        assert len(dataset.inter_feat) == 1

    def test_filter_inter_by_user_or_item_is_false(self):
        config_dict = {
            "model": "BPR",
            "dataset": "filter_inter_by_user_or_item",
            "data_path": current_path,
            "load_col": None,
            "filter_inter_by_user_or_item": False,
        }
        dataset = new_dataset(config_dict=config_dict)
        assert len(dataset.inter_feat) == 2

    def test_filter_by_inter_num_in_min_user_inter_num(self):
        config_dict = {
            "model": "BPR",
            "dataset": "filter_by_inter_num",
            "data_path": current_path,
            "load_col": None,
            "user_inter_num_interval": "[2,inf)",
        }
        dataset = new_dataset(config_dict=config_dict)
        assert dataset.user_num == 6
        assert dataset.item_num == 7

    def test_filter_by_inter_num_in_min_item_inter_num(self):
        config_dict = {
            "model": "BPR",
            "dataset": "filter_by_inter_num",
            "data_path": current_path,
            "load_col": None,
            "item_inter_num_interval": "[2,inf)",
        }
        dataset = new_dataset(config_dict=config_dict)
        assert dataset.user_num == 7
        assert dataset.item_num == 6

    def test_filter_by_inter_num_in_max_user_inter_num(self):
        config_dict = {
            "model": "BPR",
            "dataset": "filter_by_inter_num",
            "data_path": current_path,
            "load_col": None,
            "user_inter_num_interval": "(-inf,2]",
        }
        dataset = new_dataset(config_dict=config_dict)
        assert dataset.user_num == 6
        assert dataset.item_num == 7

    def test_filter_by_inter_num_in_max_item_inter_num(self):
        config_dict = {
            "model": "BPR",
            "dataset": "filter_by_inter_num",
            "data_path": current_path,
            "load_col": None,
            "item_inter_num_interval": "(-inf,2]",
        }
        dataset = new_dataset(config_dict=config_dict)
        assert dataset.user_num == 5
        assert dataset.item_num == 5

    def test_filter_by_inter_num_in_min_inter_num(self):
        config_dict = {
            "model": "BPR",
            "dataset": "filter_by_inter_num",
            "data_path": current_path,
            "load_col": None,
            "user_inter_num_interval": "[2,inf)",
            "item_inter_num_interval": "[2,inf)",
        }
        dataset = new_dataset(config_dict=config_dict)
        assert dataset.user_num == 5
        assert dataset.item_num == 5

    def test_filter_by_inter_num_in_complex_way(self):
        config_dict = {
            "model": "BPR",
            "dataset": "filter_by_inter_num",
            "data_path": current_path,
            "load_col": None,
            "user_inter_num_interval": "[2,3]",
            "item_inter_num_interval": "[2,inf)",
        }
        dataset = new_dataset(config_dict=config_dict)
        assert dataset.user_num == 3
        assert dataset.item_num == 3

    def test_rm_dup_by_first_and_filter_value(self):
        config_dict = {
            "model": "BPR",
            "dataset": "rm_dup_and_filter_value",
            "data_path": current_path,
            "load_col": None,
            "rm_dup_inter": "first",
            "val_interval": {
                "rating": "(-inf,4]",
            },
        }
        dataset = new_dataset(config_dict=config_dict)
        assert len(dataset.inter_feat) == 1

    def test_rm_dup_by_last_and_filter_value(self):
        config_dict = {
            "model": "BPR",
            "dataset": "rm_dup_and_filter_value",
            "data_path": current_path,
            "load_col": None,
            "rm_dup_inter": "last",
            "val_interval": {
                "rating": "(-inf,4]",
            },
        }
        dataset = new_dataset(config_dict=config_dict)
        assert len(dataset.inter_feat) == 2

    def test_rm_dup_and_filter_by_inter_num(self):
        config_dict = {
            "model": "BPR",
            "dataset": "rm_dup_and_filter_by_inter_num",
            "data_path": current_path,
            "load_col": None,
            "rm_dup_inter": "first",
            "user_inter_num_interval": "[2,inf)",
            "item_inter_num_interval": "[2,inf)",
        }
        dataset = new_dataset(config_dict=config_dict)
        assert len(dataset.inter_feat) == 4
        assert dataset.user_num == 3
        assert dataset.item_num == 3

    def test_filter_value_and_filter_inter_by_ui(self):
        config_dict = {
            "model": "BPR",
            "dataset": "filter_value_and_filter_inter_by_ui",
            "data_path": current_path,
            "load_col": None,
            "val_interval": {
                "age": "(-inf,2]",
                "price": "(-inf,2);(2,inf)",
            },
            "filter_inter_by_user_or_item": True,
        }
        dataset = new_dataset(config_dict=config_dict)
        assert len(dataset.inter_feat) == 2
        assert dataset.user_num == 3
        assert dataset.item_num == 3

    def test_filter_value_and_inter_num(self):
        config_dict = {
            "model": "BPR",
            "dataset": "filter_value_and_inter_num",
            "data_path": current_path,
            "load_col": None,
            "val_interval": {
                "rating": "(-inf,0]",
                "age": "(-inf,0]",
                "price": "(-inf,0]",
            },
            "user_inter_num_interval": "[2,inf)",
            "item_inter_num_interval": "[2,inf)",
        }
        dataset = new_dataset(config_dict=config_dict)
        assert len(dataset.inter_feat) == 4
        assert dataset.user_num == 3
        assert dataset.item_num == 3

    def test_filter_inter_by_ui_and_inter_num(self):
        config_dict = {
            "model": "BPR",
            "dataset": "filter_inter_by_ui_and_inter_num",
            "data_path": current_path,
            "load_col": None,
            "filter_inter_by_user_or_item": True,
            "user_inter_num_interval": "[2,inf)",
            "item_inter_num_interval": "[2,inf)",
        }
        dataset = new_dataset(config_dict=config_dict)
        assert len(dataset.inter_feat) == 4
        assert dataset.user_num == 3
        assert dataset.item_num == 3

    def test_remap_id(self):
        config_dict = {
            "model": "BPR",
            "dataset": "remap_id",
            "data_path": current_path,
            "load_col": None,
        }
        dataset = new_dataset(config_dict=config_dict)
        user_list = dataset.token2id("user_id", ["ua", "ub", "uc", "ud"])
        item_list = dataset.token2id("item_id", ["ia", "ib", "ic", "id"])
        assert (user_list == [1, 2, 3, 4]).all()
        assert (item_list == [1, 2, 3, 4]).all()
        assert (dataset.inter_feat["user_id"] == [1, 2, 3, 4]).all()
        assert (dataset.inter_feat["item_id"] == [1, 2, 3, 4]).all()
        assert (dataset.inter_feat["add_user"] == [1, 2, 3, 4]).all()
        assert (dataset.inter_feat["add_item"] == [1, 2, 3, 4]).all()
        assert (dataset.inter_feat["user_list"][0] == [1, 2]).all()
        assert (dataset.inter_feat["user_list"][1] == []).all()
        assert (dataset.inter_feat["user_list"][2] == [3, 4, 1]).all()
        assert (dataset.inter_feat["user_list"][3] == [5]).all()

    def test_remap_id_with_alias(self):
        config_dict = {
            "model": "BPR",
            "dataset": "remap_id",
            "data_path": current_path,
            "load_col": None,
            "alias_of_user_id": ["add_user", "user_list"],
            "alias_of_item_id": ["add_item"],
        }
        dataset = new_dataset(config_dict=config_dict)
        user_list = dataset.token2id("user_id", ["ua", "ub", "uc", "ud", "ue", "uf"])
        item_list = dataset.token2id("item_id", ["ia", "ib", "ic", "id", "ie", "if"])
        assert (user_list == [1, 2, 3, 4, 5, 6]).all()
        assert (item_list == [1, 2, 3, 4, 5, 6]).all()
        assert (dataset.inter_feat["user_id"] == [1, 2, 3, 4]).all()
        assert (dataset.inter_feat["item_id"] == [1, 2, 3, 4]).all()
        assert (dataset.inter_feat["add_user"] == [2, 5, 4, 6]).all()
        assert (dataset.inter_feat["add_item"] == [5, 3, 6, 1]).all()
        assert (dataset.inter_feat["user_list"][0] == [3, 5]).all()
        assert (dataset.inter_feat["user_list"][1] == []).all()
        assert (dataset.inter_feat["user_list"][2] == [1, 2, 3]).all()
        assert (dataset.inter_feat["user_list"][3] == [6]).all()

    def test_ui_feat_preparation_and_fill_nan(self):
        config_dict = {
            "model": "BPR",
            "dataset": "ui_feat_preparation_and_fill_nan",
            "data_path": current_path,
            "load_col": None,
            "filter_inter_by_user_or_item": False,
            "normalize_field": None,
            "normalize_all": None,
        }
        dataset = new_dataset(config_dict=config_dict)
        user_token_list = dataset.id2token("user_id", dataset.user_feat["user_id"])
        item_token_list = dataset.id2token("item_id", dataset.item_feat["item_id"])
        assert (user_token_list == ["[PAD]", "ua", "ub", "uc", "ud", "ue"]).all()
        assert (item_token_list == ["[PAD]", "ia", "ib", "ic", "id", "ie"]).all()
        assert dataset.inter_feat["rating"][3] == 1.0
        assert dataset.user_feat["age"][4] == 1.5
        assert dataset.item_feat["price"][4] == 1.5
        assert (dataset.inter_feat["time_list"][0] == [1.0, 2.0, 3.0]).all()
        assert (dataset.inter_feat["time_list"][1] == [2.0]).all()
        assert (dataset.inter_feat["time_list"][2] == []).all()
        assert (dataset.inter_feat["time_list"][3] == [5, 4]).all()
        assert (dataset.user_feat["profile"][0] == []).all()
        assert (dataset.user_feat["profile"][1] == [1, 2, 3]).all()
        assert (dataset.user_feat["profile"][2] == []).all()
        assert (dataset.user_feat["profile"][3] == [3]).all()
        assert (dataset.user_feat["profile"][4] == []).all()
        assert (dataset.user_feat["profile"][5] == [3, 2]).all()

    def test_set_label_by_threshold(self):
        config_dict = {
            "model": "BPR",
            "dataset": "set_label_by_threshold",
            "data_path": current_path,
            "load_col": None,
            "threshold": {
                "rating": 4,
            },
            "normalize_field": None,
            "normalize_all": None,
        }
        dataset = new_dataset(config_dict=config_dict)
        assert (dataset.inter_feat["label"] == [1.0, 0.0, 1.0, 0.0]).all()

    def test_normalize_all(self):
        config_dict = {
            "model": "BPR",
            "dataset": "normalize",
            "data_path": current_path,
            "load_col": None,
            "normalize_all": True,
        }
        dataset = new_dataset(config_dict=config_dict)
        assert (dataset.inter_feat["rating"] == [0.0, 0.25, 1.0, 0.75, 0.5]).all()
        assert (dataset.inter_feat["star"] == [1.0, 0.5, 0.0, 0.25, 0.75]).all()

    def test_normalize_field(self):
        config_dict = {
            "model": "BPR",
            "dataset": "normalize",
            "data_path": current_path,
            "load_col": None,
            "normalize_field": ["rating"],
            "normalize_all": False,
        }
        dataset = new_dataset(config_dict=config_dict)
        assert (dataset.inter_feat["rating"] == [0.0, 0.25, 1.0, 0.75, 0.5]).all()
        assert (dataset.inter_feat["star"] == [4.0, 2.0, 0.0, 1.0, 3.0]).all()

    def test_discretization_non_float_field(self):
        discretization = {"user_id": {"method": "ED", "bucket": 2}}
        config_dict = {
            "model": "BPR",
            "dataset": "normalize",
            "data_path": current_path,
            "load_col": None,
            "numerical_features": ["user_id"],
            "discretization": discretization,
        }
        dataset = new_dataset(config_dict=config_dict)
        assert dataset.config["discretization"] == {
            "user_id": {"method": "ED", "bucket": 2}
        }
        assert (dataset.inter_feat["user_id"] == [1, 2, 3, 4, 5]).all()

    def test_TO_RS_811(self):
        config_dict = {
            "model": "BPR",
            "dataset": "build_dataset",
            "data_path": current_path,
            "load_col": None,
            "eval_args": {
                "split": {"RS": [0.8, 0.1, 0.1]},
                "order": "TO",
                "mode": "labeled",
            },
        }
        train_dataset, valid_dataset, test_dataset = split_dataset(
            config_dict=config_dict
        )
        assert (
            train_dataset.inter_feat["item_id"].numpy()
            == list(range(1, 17))
            + [1]
            + [1]
            + [1]
            + [1, 2, 3]
            + list(range(1, 8))
            + list(range(1, 9))
            + list(range(1, 10))
        ).all()
        assert (
            valid_dataset.inter_feat["item_id"].numpy()
            == list(range(17, 19)) + [] + [] + [2] + [4] + [8] + [9] + [10]
        ).all()
        assert (
            test_dataset.inter_feat["item_id"].numpy()
            == list(range(19, 21)) + [] + [2] + [3] + [5] + [9] + [10] + [11]
        ).all()

    def test_TO_RS_820(self):
        config_dict = {
            "model": "BPR",
            "dataset": "build_dataset",
            "data_path": current_path,
            "load_col": None,
            "eval_args": {
                "split": {"RS": [0.8, 0.2, 0.0]},
                "order": "TO",
                "mode": "labeled",
            },
        }
        train_dataset, valid_dataset, test_dataset = split_dataset(
            config_dict=config_dict
        )
        assert (
            train_dataset.inter_feat["item_id"].numpy()
            == list(range(1, 17))
            + [1]
            + [1]
            + [1, 2]
            + [1, 2, 3, 4]
            + list(range(1, 9))
            + list(range(1, 9))
            + list(range(1, 10))
        ).all()
        assert (
            valid_dataset.inter_feat["item_id"].numpy()
            == list(range(17, 21)) + [] + [2] + [3] + [5] + [9] + [9, 10] + [10, 11]
        ).all()
        assert len(test_dataset.inter_feat) == 0

    def test_TO_RS_802(self):
        config_dict = {
            "model": "BPR",
            "dataset": "build_dataset",
            "data_path": current_path,
            "load_col": None,
            "eval_args": {
                "split": {"RS": [0.8, 0.0, 0.2]},
                "order": "TO",
                "mode": "labeled",
            },
        }
        train_dataset, valid_dataset, test_dataset = split_dataset(
            config_dict=config_dict
        )
        assert (
            train_dataset.inter_feat["item_id"].numpy()
            == list(range(1, 17))
            + [1]
            + [1]
            + [1, 2]
            + [1, 2, 3, 4]
            + list(range(1, 9))
            + list(range(1, 9))
            + list(range(1, 10))
        ).all()
        assert len(valid_dataset.inter_feat) == 0
        assert (
            test_dataset.inter_feat["item_id"].numpy()
            == list(range(17, 21)) + [] + [2] + [3] + [5] + [9] + [9, 10] + [10, 11]
        ).all()

    def test_TO_LS_valid_and_test(self):
        config_dict = {
            "model": "BPR",
            "dataset": "build_dataset",
            "data_path": current_path,
            "load_col": None,
            "eval_args": {
                "split": {"LS": "valid_and_test"},
                "order": "TO",
                "mode": "labeled",
            },
        }
        train_dataset, valid_dataset, test_dataset = split_dataset(
            config_dict=config_dict
        )
        assert (
            train_dataset.inter_feat["item_id"].numpy()
            == list(range(1, 19))
            + [1]
            + [1]
            + [1]
            + [1, 2, 3]
            + list(range(1, 8))
            + list(range(1, 9))
            + list(range(1, 10))
        ).all()
        assert (
            valid_dataset.inter_feat["item_id"].numpy()
            == list(range(19, 20)) + [] + [] + [2] + [4] + [8] + [9] + [10]
        ).all()
        assert (
            test_dataset.inter_feat["item_id"].numpy()
            == list(range(20, 21)) + [] + [2] + [3] + [5] + [9] + [10] + [11]
        ).all()

    def test_TO_LS_valid_only(self):
        config_dict = {
            "model": "BPR",
            "dataset": "build_dataset",
            "data_path": current_path,
            "load_col": None,
            "eval_args": {
                "split": {"LS": "valid_only"},
                "order": "TO",
                "mode": "labeled",
            },
        }
        train_dataset, valid_dataset, test_dataset = split_dataset(
            config_dict=config_dict
        )
        assert (
            train_dataset.inter_feat["item_id"].numpy()
            == list(range(1, 20))
            + [1]
            + [1]
            + [1, 2]
            + [1, 2, 3, 4]
            + list(range(1, 9))
            + list(range(1, 10))
            + list(range(1, 11))
        ).all()
        assert (
            valid_dataset.inter_feat["item_id"].numpy()
            == list(range(20, 21)) + [] + [2] + [3] + [5] + [9] + [10] + [11]
        ).all()
        assert len(test_dataset.inter_feat) == 0

    def test_TO_LS_test_only(self):
        config_dict = {
            "model": "BPR",
            "dataset": "build_dataset",
            "data_path": current_path,
            "load_col": None,
            "eval_args": {
                "split": {"LS": "test_only"},
                "order": "TO",
                "mode": "labeled",
            },
        }
        train_dataset, valid_dataset, test_dataset = split_dataset(
            config_dict=config_dict
        )
        assert (
            train_dataset.inter_feat["item_id"].numpy()
            == list(range(1, 20))
            + [1]
            + [1]
            + [1, 2]
            + [1, 2, 3, 4]
            + list(range(1, 9))
            + list(range(1, 10))
            + list(range(1, 11))
        ).all()
        assert len(valid_dataset.inter_feat) == 0
        assert (
            test_dataset.inter_feat["item_id"].numpy()
            == list(range(20, 21)) + [] + [2] + [3] + [5] + [9] + [10] + [11]
        ).all()

    def test_RO_RS_811(self):
        config_dict = {
            "model": "BPR",
            "dataset": "build_dataset",
            "data_path": current_path,
            "load_col": None,
            "eval_args": {
                "split": {"RS": [0.8, 0.1, 0.1]},
                "order": "RO",
                "mode": "labeled",
            },
        }
        train_dataset, valid_dataset, test_dataset = split_dataset(
            config_dict=config_dict
        )
        assert len(train_dataset.inter_feat) == 16 + 1 + 1 + 1 + 3 + 7 + 8 + 9
        assert len(valid_dataset.inter_feat) == 2 + 0 + 0 + 1 + 1 + 1 + 1 + 1
        assert len(test_dataset.inter_feat) == 2 + 0 + 1 + 1 + 1 + 1 + 1 + 1

    def test_RO_RS_820(self):
        config_dict = {
            "model": "BPR",
            "dataset": "build_dataset",
            "data_path": current_path,
            "load_col": None,
            "eval_args": {
                "split": {"RS": [0.8, 0.2, 0.0]},
                "order": "RO",
                "mode": "labeled",
            },
        }
        train_dataset, valid_dataset, test_dataset = split_dataset(
            config_dict=config_dict
        )
        assert len(train_dataset.inter_feat) == 16 + 1 + 1 + 2 + 4 + 8 + 8 + 9
        assert len(valid_dataset.inter_feat) == 4 + 0 + 1 + 1 + 1 + 1 + 2 + 2
        assert len(test_dataset.inter_feat) == 0

    def test_RO_RS_802(self):
        config_dict = {
            "model": "BPR",
            "dataset": "build_dataset",
            "data_path": current_path,
            "load_col": None,
            "eval_args": {
                "split": {"RS": [0.8, 0.0, 0.2]},
                "order": "RO",
                "mode": "labeled",
            },
        }
        train_dataset, valid_dataset, test_dataset = split_dataset(
            config_dict=config_dict
        )
        assert len(train_dataset.inter_feat) == 16 + 1 + 1 + 2 + 4 + 8 + 8 + 9
        assert len(valid_dataset.inter_feat) == 0
        assert len(test_dataset.inter_feat) == 4 + 0 + 1 + 1 + 1 + 1 + 2 + 2

    def test_TS_811_under_RO_and_TO(self):
        # TS must select rows by timestamp even under RO (the default
        # ordering), which shuffles rows before splitting. In
        # build_dataset, item_id == timestamp for every user and the
        # 90th-percentile boundary of all timestamps is 14, so only
        # user 1's interactions at t=15..20 belong in test.
        for order in ["RO", "TO"]:
            config_dict = {
                "model": "BPR",
                "dataset": "build_dataset",
                "data_path": current_path,
                "load_col": None,
                "eval_args": {
                    "split": {"TS": [0.8, 0.1, 0.1]},
                    "order": order,
                    "mode": "labeled",
                },
            }
            train_dataset, valid_dataset, test_dataset = split_dataset(
                config_dict=config_dict
            )
            assert sorted(
                train_dataset.inter_feat[train_dataset.time_field].tolist()
            ) == sorted(
                list(range(1, 13))
                + [1]
                + [1, 2]
                + list(range(1, 5))
                + list(range(1, 9)) * 2
                + list(range(1, 10))
            )
            assert sorted(
                valid_dataset.inter_feat[valid_dataset.time_field].tolist()
            ) == [1, 2, 3, 5, 9, 9, 10, 10, 11, 13, 14]
            assert sorted(
                test_dataset.inter_feat[test_dataset.time_field].tolist()
            ) == list(range(15, 21))


class TestSeqDataset:
    def test_seq_leave_one_out(self):
        config_dict = {
            "model": "GRU4Rec",
            "dataset": "seq_dataset",
            "data_path": current_path,
            "load_col": None,
            "train_neg_sample_args": None,
        }
        train_dataset, valid_dataset, test_dataset = split_dataset(
            config_dict=config_dict
        )
        assert (
            train_dataset.inter_feat[train_dataset.uid_field].numpy()
            == [1, 1, 1, 1, 1, 4, 2, 2, 3]
        ).all()
        assert (
            train_dataset.inter_feat[train_dataset.item_id_list_field][:, :5].numpy()
            == [
                [1, 0, 0, 0, 0],
                [1, 2, 0, 0, 0],
                [1, 2, 3, 0, 0],
                [1, 2, 3, 4, 0],
                [1, 2, 3, 4, 5],
                [3, 0, 0, 0, 0],
                [4, 0, 0, 0, 0],
                [4, 5, 0, 0, 0],
                [4, 0, 0, 0, 0],
            ]
        ).all()
        assert (
            train_dataset.inter_feat[train_dataset.iid_field].numpy()
            == [2, 3, 4, 5, 6, 4, 5, 6, 5]
        ).all()
        assert (
            train_dataset.inter_feat[train_dataset.item_list_length_field].numpy()
            == [1, 2, 3, 4, 5, 1, 1, 2, 1]
        ).all()

        assert (
            valid_dataset.inter_feat[valid_dataset.uid_field].numpy() == [1, 2]
        ).all()
        assert (
            valid_dataset.inter_feat[valid_dataset.item_id_list_field][:, :6].numpy()
            == [[1, 2, 3, 4, 5, 6], [4, 5, 6, 0, 0, 0]]
        ).all()
        assert (
            valid_dataset.inter_feat[valid_dataset.iid_field].numpy() == [7, 7]
        ).all()
        assert (
            valid_dataset.inter_feat[valid_dataset.item_list_length_field].numpy()
            == [6, 3]
        ).all()

        assert (
            test_dataset.inter_feat[test_dataset.uid_field].numpy() == [1, 2, 3]
        ).all()
        assert (
            test_dataset.inter_feat[test_dataset.item_id_list_field][:, :7].numpy()
            == [[1, 2, 3, 4, 5, 6, 7], [4, 5, 6, 7, 0, 0, 0], [4, 5, 0, 0, 0, 0, 0]]
        ).all()
        assert (
            test_dataset.inter_feat[test_dataset.iid_field].numpy() == [8, 8, 6]
        ).all()
        assert (
            test_dataset.inter_feat[test_dataset.item_list_length_field].numpy()
            == [7, 4, 2]
        ).all()

        assert (
            train_dataset.inter_matrix().toarray()
            == [
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0],
            ]
        ).all()
        assert (
            valid_dataset.inter_matrix().toarray()
            == [
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            ]
        ).all()
        assert (
            test_dataset.inter_matrix().toarray()
            == [
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            ]
        ).all()

    @pytest.mark.parametrize("model", ["GRU4Rec", "DIEN"])
    @pytest.mark.parametrize("max_len", [1, 3, 50])
    def test_data_augmentation(self, tmp_path, model, max_len):
        rows = [
            "user_id:token\titem_id:token\ttimestamp:float\trating:float\ttags:token_seq",
            "1\t3\t3\t3.0\tb a",
            "2\t4\t9\t1.5\ta",
            "1\t1\t1\t1.0\ta b",
            "3\t5\t5\t5.0\tb",
            "1\t2\t2\t2.0\tb",
            "1\t5\t5\t5.0\ta",
            "2\t3\t8\t0.5\ta b",
            "1\t4\t4\t4.0\ta",
            # Dropped by val_interval, together with the longest tag sequence.
            "2\t1\t7\t99.0\ta b c",
        ]
        (tmp_path / "aug").mkdir()
        (tmp_path / "aug" / "aug.inter").write_text("\n".join(rows) + "\n")
        dataset = new_dataset(
            config_dict={
                "model": model,
                "dataset": "aug",
                "data_path": str(tmp_path),
                "load_col": None,
                "MAX_ITEM_LIST_LENGTH": max_len,
                "val_interval": {"rating": "[0,10]"},
                "train_neg_sample_args": None,
            }
        )
        dataset._change_feat_format()
        aug = dataset.inter_feat

        # Per user, in order of time. User 3 has no history.
        timestamps = {1: [1, 2, 3, 4, 5], 2: [8, 9], 3: [5]}
        ratings = {1: [1, 2, 3, 4, 5], 2: [0.5, 1.5]}
        tags = {1: ["a b", "b", "b a", "a", "a"], 2: ["a b", "a"]}
        tag_id = dataset.field2token_id["tags"]
        users = dataset.id2token("user_id", aug["user_id"]).astype(int)
        lengths = aug["item_length"].tolist()
        assert users.tolist() == [1, 1, 1, 1, 2]
        assert lengths == [min(length, max_len) for length in [1, 2, 3, 4, 1]]
        assert aug["timestamp"].tolist() == [2, 3, 4, 5, 9]

        for i, (user, length) in enumerate(zip(users, lengths)):
            end = timestamps[user].index(aug["timestamp"][i])
            history = slice(end - length, end)
            for field, values in [("timestamp", timestamps), ("rating", ratings)]:
                assert aug[f"{field}_list"].shape == (5, max_len)
                assert aug[f"{field}_list"][i, :length].tolist() == (
                    values[user][history]
                )
                assert not aug[f"{field}_list"][i, length:].any()
            tag_ids = [
                ([tag_id[tag] for tag in tag_list.split()] + [0])[:2]
                for tag_list in tags[user][history]
            ]
            assert aug["tags_list"].shape == (5, max_len, 2)
            assert aug["tags_list"][i, :length].tolist() == tag_ids
            assert not aug["tags_list"][i, length:].any()

    def test_seq_split_by_ratio(self):
        config_dict = {
            "model": "GRU4Rec",
            "dataset": "seq_dataset",
            "data_path": current_path,
            "load_col": None,
            "train_neg_sample_args": None,
            "eval_args": {"split": {"RS": [0.3, 0.3, 0.4]}, "order": "TO"},
        }
        train_dataset, valid_dataset, test_dataset = split_dataset(
            config_dict=config_dict
        )
        assert (
            train_dataset.inter_feat[train_dataset.uid_field].numpy()
            == [1, 1, 1, 4, 2, 2, 3]
        ).all()
        assert (
            train_dataset.inter_feat[train_dataset.item_id_list_field][:, :3].numpy()
            == [
                [1, 0, 0],
                [1, 2, 0],
                [1, 2, 3],
                [3, 0, 0],
                [4, 0, 0],
                [4, 5, 0],
                [4, 0, 0],
            ]
        ).all()
        assert (
            train_dataset.inter_feat[train_dataset.iid_field].numpy()
            == [2, 3, 4, 4, 5, 6, 5]
        ).all()
        assert (
            train_dataset.inter_feat[train_dataset.item_list_length_field].numpy()
            == [1, 2, 3, 1, 1, 2, 1]
        ).all()

        assert (
            valid_dataset.inter_feat[valid_dataset.uid_field].numpy() == [1, 1, 2]
        ).all()
        assert (
            valid_dataset.inter_feat[valid_dataset.item_id_list_field][:, :5].numpy()
            == [[1, 2, 3, 4, 0], [1, 2, 3, 4, 5], [4, 5, 6, 0, 0]]
        ).all()
        assert (
            valid_dataset.inter_feat[valid_dataset.iid_field].numpy() == [5, 6, 7]
        ).all()
        assert (
            valid_dataset.inter_feat[valid_dataset.item_list_length_field].numpy()
            == [4, 5, 3]
        ).all()

        assert (
            test_dataset.inter_feat[test_dataset.uid_field].numpy() == [1, 1, 2, 3]
        ).all()
        assert (
            test_dataset.inter_feat[test_dataset.item_id_list_field][:, :7].numpy()
            == [
                [1, 2, 3, 4, 5, 6, 0],
                [1, 2, 3, 4, 5, 6, 7],
                [4, 5, 6, 7, 0, 0, 0],
                [4, 5, 0, 0, 0, 0, 0],
            ]
        ).all()
        assert (
            test_dataset.inter_feat[test_dataset.iid_field].numpy() == [7, 8, 8, 6]
        ).all()
        assert (
            test_dataset.inter_feat[test_dataset.item_list_length_field].numpy()
            == [6, 7, 4, 2]
        ).all()

    def test_seq_benchmark(self):
        config_dict = {
            "model": "GRU4Rec",
            "dataset": "seq_benchmark",
            "data_path": current_path,
            "load_col": None,
            "train_neg_sample_args": None,
            "benchmark_filename": ["train", "valid", "test"],
            "alias_of_item_id": ["item_id_list"],
        }
        train_dataset, valid_dataset, test_dataset = split_dataset(
            config_dict=config_dict
        )
        assert (
            train_dataset.inter_feat[train_dataset.uid_field].numpy()
            == [1, 1, 1, 2, 3, 3, 4]
        ).all()
        assert (
            train_dataset.inter_feat[train_dataset.item_id_list_field][:, :3].numpy()
            == [
                [8, 0, 0],
                [8, 1, 0],
                [8, 1, 2],
                [2, 0, 0],
                [3, 0, 0],
                [3, 4, 0],
                [3, 0, 0],
            ]
        ).all()
        assert (
            train_dataset.inter_feat[train_dataset.iid_field].numpy()
            == [1, 2, 3, 3, 4, 5, 4]
        ).all()
        assert (
            train_dataset.inter_feat[train_dataset.item_list_length_field].numpy()
            == [1, 2, 3, 1, 1, 2, 1]
        ).all()

        assert (
            valid_dataset.inter_feat[valid_dataset.uid_field].numpy() == [1, 1, 3]
        ).all()
        assert (
            valid_dataset.inter_feat[valid_dataset.item_id_list_field][:, :5].numpy()
            == [[8, 1, 2, 3, 0], [8, 1, 2, 3, 4], [3, 4, 5, 0, 0]]
        ).all()
        assert (
            valid_dataset.inter_feat[valid_dataset.iid_field].numpy() == [4, 5, 6]
        ).all()
        assert (
            valid_dataset.inter_feat[valid_dataset.item_list_length_field].numpy()
            == [4, 5, 3]
        ).all()

        assert (
            test_dataset.inter_feat[test_dataset.uid_field].numpy() == [1, 1, 3, 4]
        ).all()
        assert (
            test_dataset.inter_feat[test_dataset.item_id_list_field][:, :7].numpy()
            == [
                [8, 1, 2, 3, 4, 5, 0],
                [8, 1, 2, 3, 4, 5, 6],
                [3, 4, 5, 6, 0, 0, 0],
                [3, 4, 0, 0, 0, 0, 0],
            ]
        ).all()
        assert (
            test_dataset.inter_feat[test_dataset.iid_field].numpy() == [6, 7, 7, 5]
        ).all()
        assert (
            test_dataset.inter_feat[test_dataset.item_list_length_field].numpy()
            == [6, 7, 4, 2]
        ).all()


class TestKGDataset:
    def test_kg_remap_id(self):
        config_dict = {
            "model": "KGAT",
            "dataset": "kg_remap_id",
            "data_path": current_path,
            "load_col": None,
        }
        dataset = new_dataset(config_dict=config_dict)
        item_list = dataset.token2id("item_id", ["ib", "ic", "id"])
        entity_list = dataset.token2id("entity_id", ["eb", "ec", "ed", "ee", "ea"])
        assert (item_list == [1, 2, 3]).all()
        assert (entity_list == [1, 2, 3, 4, 5]).all()
        assert (dataset.inter_feat["user_id"] == [1, 2, 3]).all()
        assert (dataset.inter_feat["item_id"] == [1, 2, 3]).all()
        assert (dataset.kg_feat["head_id"] == [1, 2, 3, 4]).all()
        assert (dataset.kg_feat["tail_id"] == [5, 1, 2, 3]).all()

    def test_kg_reverse_r(self):
        config_dict = {
            "model": "KGAT",
            "dataset": "kg_reverse_r",
            "kg_reverse_r": True,
            "data_path": current_path,
            "load_col": None,
        }
        dataset = new_dataset(config_dict=config_dict)
        relation_list = dataset.token2id("relation_id", ["ra", "rb", "ra_r", "rb_r"])
        assert (relation_list == [1, 2, 5, 6]).all()
        assert dataset.relation_num == 10

    def test_kg_filter_by_triple_num_in_min_entity_kg_num(self):
        config_dict = {
            "model": "KGAT",
            "dataset": "kg_filter_by_triple_num",
            "data_path": current_path,
            "load_col": None,
            "entity_kg_num_interval": "[2,inf)",
        }
        dataset = new_dataset(config_dict=config_dict)
        assert dataset.entity_num == 6
        assert dataset.relation_num == 6

    def test_kg_filter_by_triple_num_in_min_relation_kg_num(self):
        config_dict = {
            "model": "KGAT",
            "dataset": "kg_filter_by_triple_num",
            "data_path": current_path,
            "load_col": None,
            "relation_kg_num_interval": "[2,inf)",
        }
        dataset = new_dataset(config_dict=config_dict)
        assert dataset.entity_num == 7
        assert dataset.relation_num == 5

    def test_kg_filter_by_triple_num_in_max_entity_kg_num(self):
        config_dict = {
            "model": "KGAT",
            "dataset": "kg_filter_by_triple_num",
            "data_path": current_path,
            "load_col": None,
            "entity_kg_num_interval": "(-inf,3]",
        }
        dataset = new_dataset(config_dict=config_dict)
        assert dataset.entity_num == 3
        assert dataset.relation_num == 3

    def test_kg_filter_by_triple_num_in_max_relation_kg_num(self):
        config_dict = {
            "model": "KGAT",
            "dataset": "kg_filter_by_triple_num",
            "data_path": current_path,
            "load_col": None,
            "relation_kg_num_interval": "(-inf,2]",
        }
        dataset = new_dataset(config_dict=config_dict)
        assert dataset.entity_num == 6
        assert dataset.relation_num == 5

    def test_kg_filter_by_triple_num_in_min_kg_num(self):
        config_dict = {
            "model": "KGAT",
            "dataset": "kg_filter_by_triple_num",
            "data_path": current_path,
            "load_col": None,
            "entity_kg_num_interval": "[1,inf)",
            "relation_kg_num_interval": "[2,inf)",
        }
        dataset = new_dataset(config_dict=config_dict)
        assert dataset.entity_num == 7
        assert dataset.relation_num == 5

    def test_kg_filter_by_triple_num_in_complex_way(self):
        config_dict = {
            "model": "KGAT",
            "dataset": "kg_filter_by_triple_num",
            "data_path": current_path,
            "load_col": None,
            "entity_kg_num_interval": "[1,4]",
            "relation_kg_num_interval": "[2,inf)",
        }
        dataset = new_dataset(config_dict=config_dict)
        assert dataset.entity_num == 7
        assert dataset.relation_num == 5


class TestInteraction:
    def test_numpy_scalar_conversion(self):
        from recbole.data.interaction import _convert_to_tensor

        float_tensor = _convert_to_tensor(np.array([np.float32(1.5)]))
        int_tensor = _convert_to_tensor(np.array([np.int32(2)]))

        assert float_tensor.item() == pytest.approx(1.5)
        assert int_tensor.item() == 2

    def test_fill_nan_float_seq(self):
        # Regression: _fill_nan used the removed np.float alias for
        # FLOAT_SEQ fields, raising AttributeError on NumPy >= 1.24.
        import pandas as pd

        from recbole.data.dataset import Dataset
        from recbole.utils import FeatureType

        dataset = Dataset.__new__(Dataset)
        dataset.logger = logging.getLogger(__name__)
        dataset.feat_name_list = ["item_feat"]
        dataset.field2type = {"vec": FeatureType.FLOAT_SEQ}
        dataset.item_feat = pd.DataFrame({"vec": [np.array([1.0, 2.0]), float("nan")]})

        dataset._fill_nan()

        filled = dataset.item_feat["vec"].iloc[1]
        assert isinstance(filled, np.ndarray)
        assert filled.dtype == float
        assert filled.size == 0


if __name__ == "__main__":
    pytest.main()

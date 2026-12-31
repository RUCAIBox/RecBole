# -*- encoding: utf-8 -*-
# @Time    :   2020/11/1
# @Author  :   Kaiyuan Li
# @email   :   tsotfsk@outlook.com

# UPDATE
# @Time    :    2021/7/2, 2021/7/5
# @Author  :    Zihan Lin, Zhichao Feng
# @email   :    zhlin@ruc.edu.cn, fzcbupt@gmail.com

import os
import sys
import unittest

sys.path.append(os.getcwd())
from collections import Counter
from types import SimpleNamespace

import numpy as np
import torch
from recbole.config import Config
from recbole.evaluator import Collector, Evaluator
from recbole.evaluator.register import metrics_dict

parameters_dict = {
    "topk": [10],
    "metric_decimal_place": 4,
}

config = Config("BPR", "ml-1m", config_dict=parameters_dict)
pos_idx = np.array(
    [
        [0, 0, 0],
        [1, 1, 1],
        [1, 0, 1],
        [0, 0, 1],
    ]
)
pos_len = np.array([1, 3, 4, 2])

item_matrix = np.array([[5, 7, 3], [4, 5, 2], [2, 3, 5], [1, 4, 6], [5, 3, 7]])

num_items = 8

item_count = {1: 0, 2: 1, 3: 2, 4: 3, 5: 4, 6: 5}


class TestTopKMetrics(unittest.TestCase):
    def test_hit(self):
        name = "hit"
        Metric = metrics_dict[name](config)
        self.assertEqual(
            Metric.metric_info(pos_idx).tolist(),
            np.array([[0, 0, 0], [1, 1, 1], [1, 1, 1], [0, 0, 1]]).tolist(),
        )

    def test_ndcg(self):
        name = "ndcg"
        Metric = metrics_dict[name](config)
        self.assertEqual(
            Metric.metric_info(pos_idx, pos_len).tolist(),
            np.array(
                [
                    [0, 0, 0],
                    [1, 1, 1],
                    [
                        1,
                        (1 / np.log2(2) / (1 / np.log2(2) + 1 / np.log2(3))),
                        (
                            (1 / np.log2(2) + 1 / np.log2(4))
                            / (1 / np.log2(2) + 1 / np.log2(3) + 1 / np.log2(4))
                        ),
                    ],
                    [0, 0, (1 / np.log2(4) / (1 / np.log2(2) + 1 / np.log2(3)))],
                ]
            ).tolist(),
        )

    def test_mrr(self):
        name = "mrr"
        Metric = metrics_dict[name](config)
        self.assertEqual(
            Metric.metric_info(pos_idx).tolist(),
            np.array([[0, 0, 0], [1, 1, 1], [1, 1, 1], [0, 0, 1 / 3]]).tolist(),
        )

    def test_map(self):
        name = "map"
        Metric = metrics_dict[name](config)
        self.assertEqual(
            Metric.metric_info(pos_idx, pos_len).tolist(),
            np.array(
                [
                    [0, 0, 0],
                    [1, 1, 1],
                    [1, (1 / 2), (1 / 3) * ((1 / 1) + (2 / 3))],
                    [0, 0, (1 / 3) * (1 / 2)],
                ]
            ).tolist(),
        )

    def test_rank_metrics_at_each_cutoff(self):
        # Misses, delayed and repeated hits, and more positives than candidates.
        hits = np.array(
            [[0, 0, 0, 0], [0, 1, 0, 1], [1, 0, 1, 0], [0, 0, 0, 1]],
            dtype=bool,
        )
        lengths = np.array([0, 2, 5, 1])
        for name in ["mrr", "map", "ndcg"]:
            metric = metrics_dict[name](config)
            if name == "mrr":
                scores = metric.metric_info(hits)
            else:
                scores = metric.metric_info(hits, lengths)
            for row, length in enumerate(lengths):
                for k in range(1, hits.shape[1] + 1):
                    ranks = np.flatnonzero(hits[row, :k]) + 1
                    if not len(ranks):
                        expected = 0.0
                    elif name == "mrr":
                        expected = 1 / ranks[0]
                    elif name == "map":
                        expected = (np.arange(1, len(ranks) + 1) / ranks).sum()
                        expected /= min(k, length)
                    else:
                        ideal = np.arange(1, min(k, length) + 1)
                        expected = (1 / np.log2(ranks + 1)).sum()
                        expected /= (1 / np.log2(ideal + 1)).sum()
                    self.assertAlmostEqual(scores[row, k - 1], expected)

    def test_cutoff_can_exceed_positive_count_dtype(self):
        hits = np.arange(300)[None, :] < 60
        lengths = np.array([60], dtype=np.uint8)
        for name in ["map", "ndcg"]:
            with self.subTest(name=name):
                scores = metrics_dict[name](config).metric_info(hits, lengths)
                np.testing.assert_allclose(scores, 1.0)

    def test_recall(self):
        name = "recall"
        Metric = metrics_dict[name](config)
        self.assertEqual(
            Metric.metric_info(pos_idx, pos_len).tolist(),
            np.array(
                [[0, 0, 0], [1 / 3, 2 / 3, 3 / 3], [1 / 4, 1 / 4, 2 / 4], [0, 0, 1 / 2]]
            ).tolist(),
        )

    def test_precision(self):
        name = "precision"
        Metric = metrics_dict[name](config)
        self.assertEqual(
            Metric.metric_info(pos_idx).tolist(),
            np.array(
                [[0, 0, 0], [1 / 1, 2 / 2, 3 / 3], [1 / 1, 1 / 2, 2 / 3], [0, 0, 1 / 3]]
            ).tolist(),
        )

    def test_itemcoverage(self):
        name = "itemcoverage"
        Metric = metrics_dict[name](config)
        self.assertEqual(Metric.get_coverage(item_matrix, num_items), 7 / 8)

    def test_averagepopularity(self):
        name = "averagepopularity"
        Metric = metrics_dict[name](config)
        self.assertEqual(
            Metric.metric_info(Metric.get_pop(item_matrix, item_count)).tolist(),
            np.array(
                [
                    [4 / 1, 4 / 2, 6 / 3],
                    [3 / 1, 7 / 2, 8 / 3],
                    [1 / 1, 3 / 2, 7 / 3],
                    [0 / 1, 3 / 2, 8 / 3],
                    [4 / 1, 6 / 2, 6 / 3],
                ]
            ).tolist(),
        )

    def test_giniindex(self):
        name = "giniindex"
        Metric = metrics_dict[name](config)
        self.assertEqual(
            Metric.get_gini(item_matrix, num_items),
            ((-7) * 0 + (-5) * 1 + (-3) * 1 + (-1) * 2 + 1 * 2 + 3 * 2 + 5 * 3 + 7 * 4)
            / (8 * (3 * 5)),
        )

    def test_shannonentropy(self):
        name = "shannonentropy"
        Metric = metrics_dict[name](config)
        self.assertEqual(
            Metric.get_entropy(item_matrix),
            -np.mean(
                [
                    1 / 15 * np.log(1 / 15),
                    2 / 15 * np.log(2 / 15),
                    3 / 15 * np.log(3 / 15),
                    2 / 15 * np.log(2 / 15),
                    4 / 15 * np.log(4 / 15),
                    1 / 15 * np.log(1 / 15),
                    2 / 15 * np.log(2 / 15),
                ]
            ),
        )

    def test_tailpercentage(self):
        name = "tailpercentage"
        Metric = metrics_dict[name](config)
        self.assertEqual(
            Metric.metric_info(Metric.get_tail(item_matrix, item_count)).tolist(),
            np.array(
                [
                    [0 / 1, 0 / 2, 0 / 3],
                    [0 / 1, 0 / 2, 0 / 3],
                    [0 / 1, 0 / 2, 0 / 3],
                    [1 / 1, 1 / 2, 1 / 3],
                    [0 / 1, 0 / 2, 0 / 3],
                ]
            ).tolist(),
        )

    def test_collected_data_based_metrics(self):
        # the resources collected from the training data are plain Python
        # objects (an int and a Counter), not tensors
        collector_config = {
            "metrics": [
                "ItemCoverage",
                "GiniIndex",
                "AveragePopularity",
                "TailPercentage",
            ],
            "metric_decimal_place": 4,
            "eval_args": {"mode": "full"},
            "topk": [2],
            "tail_ratio": 0.5,
            "device": "cpu",
            "ITEM_ID_FIELD": "item_id",
            "USER_ID_FIELD": "user_id",
        }
        item_counter = Counter({1: 10, 2: 4, 3: 2})
        train_data = SimpleNamespace(
            dataset=SimpleNamespace(num=lambda field: 4, item_counter=item_counter)
        )
        collector = Collector(collector_config)
        collector.data_collect(train_data)
        evaluator = Evaluator(collector_config)
        # top-2 items are [1, 2] for the first user and [2, 3] for the second one
        scores = torch.tensor([[0.1, 0.9, 0.8, 0.2], [0.3, 0.2, 0.9, 0.7]])
        expected = {
            "itemcoverage@2": 3 / 4,
            "giniindex@2": ((-1) * 1 + 1 * 1 + 3 * 2) / (4 * 4),
            "averagepopularity@2": ((10 + 4) / 2 + (4 + 2) / 2) / 2,
            "tailpercentage@2": (0 / 2 + 1 / 2) / 2,
        }
        # the data resources have to survive from one evaluation to the next
        for _ in range(2):
            collector.eval_batch_collect(scores, None, None, None)
            result = evaluator.evaluate(collector.get_data_struct())
            self.assertEqual(dict(result), expected)


class TestNoNumpyAliasPatch(unittest.TestCase):
    def test_metrics_do_not_rely_on_removed_numpy_aliases(self):
        # np.float/np.bool were removed in NumPy 1.24; the metrics must not
        # need Config to monkey-patch them back onto the numpy module.
        if np.lib.NumpyVersion(np.__version__) >= "1.24.0":
            self.assertFalse(hasattr(np, "float"))
            self.assertFalse(hasattr(np, "bool"))
        for name in ["mrr", "map", "ndcg"]:
            Metric = metrics_dict[name](config)
            if name == "mrr":
                result = Metric.metric_info(pos_idx)
            else:
                result = Metric.metric_info(pos_idx, pos_len)
            self.assertEqual(result.shape, pos_idx.shape)
            self.assertTrue(np.isfinite(result).all())

    def test_gauc_without_removed_numpy_aliases(self):
        Metric = metrics_dict["gauc"](config)
        result = Metric.metric_info(
            pos_rank_sum=np.array([[3.0], [1.0]]),
            user_len_list=np.array([4, 4]),
            pos_len_list=np.array([2, 1]),
        )
        self.assertTrue(np.isfinite(result))


if __name__ == "__main__":
    unittest.main()

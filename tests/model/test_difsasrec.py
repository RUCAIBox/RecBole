# -*- coding: utf-8 -*-
"""
Standalone smoke tests for DIFSASRec.

Runs without the full RecBole quick_start infrastructure (no ray required).
Covers:
  - forward / calculate_loss (CE and BPR) / predict / full_sort_predict
  - all three fusion types: sum, concat, gate
  - with and without context towers
"""

import math
import types
import unittest

import torch
import torch.nn as nn

from recbole.model.sequential_recommender.difsasrec import DIFSASRec
from recbole.utils import FeatureType

# ---------------------------------------------------------------------------
# Minimal stubs
# ---------------------------------------------------------------------------


class _MockItemFeat:
    def __init__(self, data: dict):
        self._data = data

    def __getitem__(self, key):
        return self._data[key]

    def __contains__(self, key):
        return key in self._data


class _MockDataset:
    def __init__(
        self, n_items=50, context_fields=None, item_fields=None, numerical_features=()
    ):
        self.n_items = n_items
        self.field2type = {}
        self.config = {"numerical_features": list(numerical_features)}
        feat_data = {}

        # item_fields: {name: FeatureType} for item features that are not
        # frozen context vectors (e.g. TOKEN / TOKEN_SEQ / FLOAT columns)
        for field, ftype in (item_fields or {}).items():
            self.field2type[field] = ftype
            feat_data[field] = torch.zeros(n_items, dtype=torch.long)

        if context_fields:
            for field, dim in context_fields.items():
                self.field2type[field] = FeatureType.FLOAT_SEQ
                feat_data[field] = torch.randn(n_items, dim)

        self.item_feat = _MockItemFeat(feat_data)

    def num(self, field):
        return self.n_items


class _MockConfig(dict):
    """dict subclass; indexing only, like RecBole's Config (no ``.get``)."""

    get = None  # fail loudly if the model ever calls config.get(...)

    def __init__(self, extra=None):
        defaults = {
            # SequentialRecommender fields
            "USER_ID_FIELD": "user_id",
            "ITEM_ID_FIELD": "item_id",
            "LIST_SUFFIX": "_list",
            "ITEM_LIST_LENGTH_FIELD": "item_length",
            "NEG_PREFIX": "neg_",
            "MAX_ITEM_LIST_LENGTH": 10,
            "device": torch.device("cpu"),
            # DIFSASRec fields
            "n_layers": 2,
            "n_heads": 2,
            "hidden_size": 16,
            "inner_size": 32,
            "hidden_dropout_prob": 0.0,
            "attn_dropout_prob": 0.0,
            "hidden_act": "gelu",
            "layer_norm_eps": 1e-12,
            "initializer_range": 0.02,
            "dif_fusion_type": "sum",
            "loss_type": "CE",
            "context_fields": [],
            "context_compression_ratio": 0.5,
            "selected_features": [],
            "pooling_mode": "mean",
            "attribute_hidden_size": [64],
            "lamdas": [0.1],
            "attribute_predictor": "",
        }
        if extra:
            defaults.update(extra)
        super().__init__(defaults)


class _MockInteraction(dict):
    """dict-like interaction batch."""

    pass


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

B, L = 4, 10  # batch size, sequence length
N_ITEMS = 50


def _make_interaction(config, loss_type):
    item_seq = torch.randint(1, N_ITEMS, (B, L))
    item_seq_len = torch.randint(1, L + 1, (B,))
    pos_items = torch.randint(1, N_ITEMS, (B,))

    inter = _MockInteraction(
        {
            config["ITEM_ID_FIELD"] + config["LIST_SUFFIX"]: item_seq,
            config["ITEM_LIST_LENGTH_FIELD"]: item_seq_len,
            config["ITEM_ID_FIELD"]: pos_items,
        }
    )
    if loss_type == "BPR":
        neg_items = torch.randint(1, N_ITEMS, (B,))
        inter[config["NEG_PREFIX"] + config["ITEM_ID_FIELD"]] = neg_items
    return inter


def _build_model(fusion_type="sum", loss_type="CE", context_fields_dims=None):
    cfg = _MockConfig(
        {
            "dif_fusion_type": fusion_type,
            "loss_type": loss_type,
            "context_fields": (
                list(context_fields_dims.keys()) if context_fields_dims else []
            ),
        }
    )
    dataset = _MockDataset(n_items=N_ITEMS, context_fields=context_fields_dims)
    model = DIFSASRec(cfg, dataset).eval()
    return model, cfg


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestDIFSASRecFusionTypes(unittest.TestCase):

    def _run_forward_and_loss(self, fusion_type, loss_type):
        model, cfg = _build_model(fusion_type=fusion_type, loss_type=loss_type)
        inter = _make_interaction(cfg, loss_type)

        with torch.no_grad():
            loss = model.calculate_loss(inter)
        self.assertFalse(torch.isnan(loss), f"NaN loss ({fusion_type}, {loss_type})")
        self.assertFalse(torch.isinf(loss), f"Inf loss ({fusion_type}, {loss_type})")

    def test_sum_fusion_CE(self):
        self._run_forward_and_loss("sum", "CE")

    def test_sum_fusion_BPR(self):
        self._run_forward_and_loss("sum", "BPR")

    def test_concat_fusion_CE(self):
        self._run_forward_and_loss("concat", "CE")

    def test_concat_fusion_BPR(self):
        self._run_forward_and_loss("concat", "BPR")

    def test_gate_fusion_CE(self):
        self._run_forward_and_loss("gate", "CE")

    def test_gate_fusion_BPR(self):
        self._run_forward_and_loss("gate", "BPR")


class TestDIFSASRecOutputShapes(unittest.TestCase):

    def test_forward_shape(self):
        model, cfg = _build_model()
        item_seq = torch.randint(1, N_ITEMS, (B, L))
        item_seq_len = torch.randint(1, L + 1, (B,))
        with torch.no_grad():
            out = model.forward(item_seq, item_seq_len)
        self.assertEqual(out.shape, (B, 16))  # hidden_size=16

    def test_predict_shape(self):
        model, cfg = _build_model()
        inter = _make_interaction(cfg, "CE")
        with torch.no_grad():
            scores = model.predict(inter)
        self.assertEqual(scores.shape, (B,))

    def test_full_sort_predict_shape(self):
        model, cfg = _build_model()
        inter = _make_interaction(cfg, "CE")
        with torch.no_grad():
            scores = model.full_sort_predict(inter)
        self.assertEqual(scores.shape, (B, N_ITEMS))


class TestDIFSASRecWithContextTowers(unittest.TestCase):

    def test_single_tower_sum(self):
        model, cfg = _build_model(
            fusion_type="sum",
            context_fields_dims={"feat_a": 32},
        )
        inter = _make_interaction(cfg, "CE")
        with torch.no_grad():
            loss = model.calculate_loss(inter)
        self.assertFalse(torch.isnan(loss))

    def test_two_towers_concat(self):
        model, cfg = _build_model(
            fusion_type="concat",
            context_fields_dims={"feat_a": 32, "feat_b": 64},
        )
        inter = _make_interaction(cfg, "CE")
        with torch.no_grad():
            loss = model.calculate_loss(inter)
        self.assertFalse(torch.isnan(loss))

    def test_two_towers_gate(self):
        model, cfg = _build_model(
            fusion_type="gate",
            context_fields_dims={"feat_a": 32, "feat_b": 64},
        )
        inter = _make_interaction(cfg, "CE")
        with torch.no_grad():
            loss = model.calculate_loss(inter)
        self.assertFalse(torch.isnan(loss))

    def test_context_weights_frozen(self):
        """Context lookup embedding weights must not accumulate gradients."""
        model, cfg = _build_model(
            fusion_type="sum",
            context_fields_dims={"feat_a": 32},
        )
        inter = _make_interaction(cfg, "CE")
        loss = model.calculate_loss(inter)
        loss.backward()
        self.assertIsNone(
            model.context_lookup["feat_a"].weight.grad,
            "context_lookup weights should be frozen (requires_grad=False)",
        )


class TestDIFSASRecAttributeLoss(unittest.TestCase):
    """AAP loss follows AIM-SE/DIF-SR sasrecd.py: BCE, padding class skipped."""

    def _stub(self, n_attr=4):
        stub = types.SimpleNamespace(
            selected_features=["cat"],
            ap=[nn.Linear(2, n_attr)],
            n_attributes={"cat": n_attr},
            lamdas=[2.0],
            attribute_loss_fct=nn.BCEWithLogitsLoss(reduction="none"),
        )
        with torch.no_grad():
            stub.ap[0].weight.zero_()
            stub.ap[0].bias.zero_()
        return stub

    def test_padding_column_is_ignored_and_lamda_applied(self):
        stub = self._stub()
        seq_output = torch.zeros(2, 2)
        # zero logits -> BCE per cell is log(2) for every column (labels 0/1)
        # TOKEN_SEQ labels with many padding tokens must not change the loss
        few_pad = {"cat": torch.tensor([[1, 2, 0], [3, 0, 0]])}
        many_pad = {"cat": torch.tensor([[1, 2, 0, 0, 0], [3, 0, 0, 0, 0]])}
        loss_a = DIFSASRec._attribute_loss(stub, seq_output, few_pad)
        loss_b = DIFSASRec._attribute_loss(stub, seq_output, many_pad)
        self.assertAlmostEqual(loss_a.item(), 2.0 * math.log(2), places=5)
        self.assertAlmostEqual(loss_a.item(), loss_b.item(), places=6)

    def test_padding_column_logits_do_not_affect_loss(self):
        stub = self._stub()
        with torch.no_grad():
            stub.ap[0].bias[0] = 50.0  # huge logit only for the padding class
        seq_output = torch.zeros(2, 2)
        loss = DIFSASRec._attribute_loss(
            stub, seq_output, {"cat": torch.tensor([1, 2])}
        )
        self.assertAlmostEqual(loss.item(), 2.0 * math.log(2), places=5)

    def test_duplicate_tokens_give_binary_targets(self):
        stub = self._stub()
        with torch.no_grad():
            stub.ap[0].bias.fill_(1.0)  # BCE only depends on the target if logit != 0
        seq_output = torch.zeros(2, 2)
        dup = {"cat": torch.tensor([[1, 1, 1, 0], [2, 3, 3, 0]])}
        once = {"cat": torch.tensor([[1, 0, 0, 0], [2, 3, 0, 0]])}
        loss_dup = DIFSASRec._attribute_loss(stub, seq_output, dup)
        loss_once = DIFSASRec._attribute_loss(stub, seq_output, once)
        # a repeated token must not turn the target into 2.0 (negative BCE)
        self.assertGreaterEqual(loss_dup.item(), 0.0)
        self.assertAlmostEqual(loss_dup.item(), loss_once.item(), places=6)

    def test_mlp_head_handles_batch_of_one(self):
        # the last training batch can have a single row (drop_last=False)
        stub = types.SimpleNamespace(
            attribute_predictor="MLP", hidden_size=8, layer_norm_eps=1e-12
        )
        head = DIFSASRec._build_attribute_predictor(stub, 5).train()
        self.assertFalse(any(isinstance(m, nn.BatchNorm1d) for m in head.modules()))
        self.assertEqual(head(torch.randn(1, 8)).shape, (1, 5))

    def test_single_valued_token_feature(self):
        stub = self._stub()
        loss = DIFSASRec._attribute_loss(
            stub, torch.zeros(3, 2), {"cat": torch.tensor([1, 2, 3])}
        )
        self.assertTrue(torch.isfinite(loss))


class TestDIFSASRecConfigValidation(unittest.TestCase):
    """Bad option combinations raise a clear ValueError in __init__."""

    def _build(self, extra, dataset=None):
        cfg = _MockConfig(extra)
        dataset = dataset or _MockDataset(n_items=N_ITEMS)
        return DIFSASRec(cfg, dataset)

    def test_aap_with_bpr_loss_rejected(self):
        with self.assertRaisesRegex(ValueError, "only supported with loss_type 'CE'"):
            self._build(
                {
                    "loss_type": "BPR",
                    "attribute_predictor": "linear",
                    "selected_features": ["cat"],
                }
            )

    def test_selected_feature_missing_from_item_feat(self):
        with self.assertRaisesRegex(ValueError, "not an item feature"):
            self._build({"selected_features": ["nope"]})

    def test_selected_feature_not_item_feature_when_no_item_feat(self):
        dataset = _MockDataset(n_items=N_ITEMS)
        dataset.item_feat = None
        with self.assertRaisesRegex(ValueError, "not an item feature"):
            self._build({"selected_features": ["cat"]}, dataset)

    def test_float_feature_needs_numerical_features(self):
        dataset = _MockDataset(item_fields={"price": FeatureType.FLOAT})
        with self.assertRaisesRegex(ValueError, "numerical_features"):
            self._build({"selected_features": ["price"]}, dataset)

    def test_aap_rejects_float_feature_even_if_numerical(self):
        dataset = _MockDataset(
            item_fields={"price": FeatureType.FLOAT}, numerical_features=["price"]
        )
        with self.assertRaisesRegex(ValueError, "needs TOKEN or TOKEN_SEQ"):
            self._build(
                {"selected_features": ["price"], "attribute_predictor": "linear"},
                dataset,
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)

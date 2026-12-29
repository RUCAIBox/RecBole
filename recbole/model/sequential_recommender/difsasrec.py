# -*- coding: utf-8 -*-
# @Time    : 2026/03/04
# @Author  : Tal Cordova
# @Email   : talcordova56@gmail.com

r"""
DIF-SASRec
################################################

Reference:
    Yueqi Xie et al. "Decoupled Side Information Fusion for Sequential Recommendation."
    In SIGIR 2022.

Reference code:
    https://github.com/AIM-SE/DIF-SR
"""

import copy
import math

import torch
import torch.nn as nn

from recbole.model.abstract_recommender import SequentialRecommender
from recbole.model.layers import FeatureSeqEmbLayer, FeedForward, VanillaAttention
from recbole.model.loss import BPRLoss
from recbole.utils import FeatureType

# ---------------------------------------------------------------------------
# Module-private DIF attention layers
# (promoted to recbole/model/layers.py if adopted more broadly)
# ---------------------------------------------------------------------------


class _DIFMultiHeadAttention(nn.Module):
    """
    Decoupled Information Fusion Multi-Head Self-Attention.

    Computes separate attention logits for:
      - item embeddings  (standard Q / K / V)
      - position embeddings  (separate Q / K, shared V)
      - each optional context tower  (separate Q / K per tower, shared V)

    All logits are fused *before* softmax so each source independently
    shapes the attention distribution.

    Fusion strategies (``fusion_type``):
      - ``'sum'``    element-wise sum of all score matrices (default).
      - ``'concat'`` concatenate along seq axis then linear-project back.
      - ``'gate'``   weighted combination via ``VanillaAttention``.
    """

    def __init__(
        self,
        n_heads,
        hidden_size,
        tower_hidden_sizes,
        hidden_dropout_prob=0.2,
        attn_dropout_prob=0.2,
        layer_norm_eps=1e-12,
        fusion_type="sum",
        max_len=50,
    ):
        super().__init__()

        if fusion_type not in ("sum", "concat", "gate"):
            raise ValueError(
                f"fusion_type must be one of 'sum', 'concat', 'gate'; got {fusion_type!r}"
            )
        if hidden_size % n_heads != 0:
            raise ValueError(
                f"hidden_size ({hidden_size}) must be divisible by n_heads ({n_heads})"
            )

        self.num_attention_heads = n_heads
        self.attention_head_size = hidden_size // n_heads
        self.all_head_size = self.num_attention_heads * self.attention_head_size
        self.fusion_type = fusion_type
        self.tower_names = list(tower_hidden_sizes.keys())

        # Per-tower head sizes (tower dim may differ from hidden_size)
        self.tower_attention_head_sizes = {}
        self.tower_all_head_sizes = {}
        for name, dim in tower_hidden_sizes.items():
            head_size = max(1, dim // n_heads)
            self.tower_attention_head_sizes[name] = head_size
            self.tower_all_head_sizes[name] = n_heads * head_size

        # Item Q / K / V
        self.query = nn.Linear(hidden_size, self.all_head_size)
        self.key = nn.Linear(hidden_size, self.all_head_size)
        self.value = nn.Linear(hidden_size, self.all_head_size)

        # Position Q / K  (V is shared from item path)
        self.query_p = nn.Linear(hidden_size, self.all_head_size)
        self.key_p = nn.Linear(hidden_size, self.all_head_size)

        # Per-tower Q / K
        self.query_layers = nn.ModuleDict()
        self.key_layers = nn.ModuleDict()
        for name, dim in tower_hidden_sizes.items():
            out = self.tower_all_head_sizes[name]
            self.query_layers[name] = nn.Linear(dim, out)
            self.key_layers[name] = nn.Linear(dim, out)

        # Fusion mechanism (built only when needed)
        if fusion_type == "concat":
            num_sources = len(self.tower_names) + 2  # towers + item + position
            self.fusion_layer = nn.Linear(max_len * num_sources, max_len)
        elif fusion_type == "gate":
            self.fusion_layer = VanillaAttention(max_len, max_len)

        self.attn_dropout = nn.Dropout(attn_dropout_prob)
        self.dense = nn.Linear(hidden_size, hidden_size)
        self.LayerNorm = nn.LayerNorm(hidden_size, eps=layer_norm_eps)
        self.out_dropout = nn.Dropout(hidden_dropout_prob)

    def _transpose(self, x):
        """[B, L, H] → [B, heads, L, head_dim]"""
        s = x.size()[:-1] + (self.num_attention_heads, self.attention_head_size)
        return x.view(*s).permute(0, 2, 1, 3)

    def _transpose_tower(self, x, name):
        """[B, L, tower_H] → [B, heads, L, tower_head_dim]"""
        h = self.tower_attention_head_sizes[name]
        s = x.size()[:-1] + (self.num_attention_heads, h)
        return x.view(*s).permute(0, 2, 1, 3)

    def forward(
        self, input_tensor, tower_embeddings, position_embedding, attention_mask
    ):
        """
        Args:
            input_tensor (Tensor): item embeddings  ``[B, L, H]``
            tower_embeddings (dict): name → ``[B, L, tower_dim]``
            position_embedding (Tensor): ``[B, L, H]``
            attention_mask (Tensor): causal mask ``[B, 1, L, L]``  (0 / -10000)
        Returns:
            Tensor: ``[B, L, H]``
        """
        # --- item scores ---
        iq = self._transpose(self.query(input_tensor))  # [B, H, L, hd]
        ik = self._transpose(self.key(input_tensor))
        iv = self._transpose(self.value(input_tensor))
        item_scores = torch.matmul(iq, ik.transpose(-1, -2))  # [B, H, L, L]

        # --- position scores ---
        pq = self._transpose(self.query_p(position_embedding))
        pk = self._transpose(self.key_p(position_embedding))
        pos_scores = torch.matmul(pq, pk.transpose(-1, -2))  # [B, H, L, L]

        # --- tower scores ---
        tower_score_list = []
        for name in self.tower_names:
            if name in tower_embeddings:
                t = tower_embeddings[name]
                tq = self._transpose_tower(self.query_layers[name](t), name)
                tk = self._transpose_tower(self.key_layers[name](t), name)
                # [B, heads, L, L] → unsqueeze at dim=-2 → [B, heads, L, 1, L]
                tower_score_list.append(
                    torch.matmul(tq, tk.transpose(-1, -2)).unsqueeze(-2)
                )

        # --- fuse (item + position + towers share one path) ---
        score_list = [item_scores, pos_scores] + [
            t.squeeze(-2) for t in tower_score_list
        ]
        if self.fusion_type == "sum":
            attention_scores = sum(score_list)
        elif self.fusion_type == "concat":
            attention_scores = self.fusion_layer(torch.cat(score_list, dim=-1))
        else:  # gate
            stacked = torch.stack(score_list, dim=-2)  # [B, heads, L, S, L]
            attention_scores, _ = self.fusion_layer(stacked)

        attention_scores = attention_scores / math.sqrt(self.attention_head_size)
        attention_scores = attention_scores + attention_mask

        attention_probs = torch.softmax(attention_scores, dim=-1)
        attention_probs = self.attn_dropout(attention_probs)

        ctx = torch.matmul(attention_probs, iv)
        ctx = ctx.permute(0, 2, 1, 3).contiguous()
        ctx = ctx.view(ctx.size()[:-2] + (self.all_head_size,))

        hidden_states = self.dense(ctx)
        hidden_states = self.out_dropout(hidden_states)
        hidden_states = self.LayerNorm(hidden_states + input_tensor)
        return hidden_states


class _DIFTransformerLayer(nn.Module):
    def __init__(
        self,
        n_heads,
        hidden_size,
        tower_hidden_sizes,
        intermediate_size,
        hidden_dropout_prob=0.2,
        attn_dropout_prob=0.2,
        hidden_act="gelu",
        layer_norm_eps=1e-12,
        fusion_type="sum",
        max_len=50,
    ):
        super().__init__()
        self.attention = _DIFMultiHeadAttention(
            n_heads=n_heads,
            hidden_size=hidden_size,
            tower_hidden_sizes=tower_hidden_sizes,
            hidden_dropout_prob=hidden_dropout_prob,
            attn_dropout_prob=attn_dropout_prob,
            layer_norm_eps=layer_norm_eps,
            fusion_type=fusion_type,
            max_len=max_len,
        )
        # Reuse RecBole's existing FeedForward
        self.intermediate = FeedForward(
            hidden_size=hidden_size,
            inner_size=intermediate_size,
            hidden_dropout_prob=hidden_dropout_prob,
            hidden_act=hidden_act,
            layer_norm_eps=layer_norm_eps,
        )

    def forward(
        self, hidden_states, tower_embeddings, position_embedding, attention_mask
    ):
        attn_out = self.attention(
            hidden_states, tower_embeddings, position_embedding, attention_mask
        )
        return self.intermediate(attn_out)


class _DIFTransformerEncoder(nn.Module):
    def __init__(
        self,
        n_layers=2,
        n_heads=2,
        hidden_size=64,
        tower_hidden_sizes=None,
        inner_size=256,
        hidden_dropout_prob=0.5,
        attn_dropout_prob=0.5,
        hidden_act="gelu",
        layer_norm_eps=1e-12,
        fusion_type="sum",
        max_len=50,
    ):
        super().__init__()
        tower_hidden_sizes = tower_hidden_sizes or {}
        layer = _DIFTransformerLayer(
            n_heads=n_heads,
            hidden_size=hidden_size,
            tower_hidden_sizes=tower_hidden_sizes,
            intermediate_size=inner_size,
            hidden_dropout_prob=hidden_dropout_prob,
            attn_dropout_prob=attn_dropout_prob,
            hidden_act=hidden_act,
            layer_norm_eps=layer_norm_eps,
            fusion_type=fusion_type,
            max_len=max_len,
        )
        self.layers = nn.ModuleList([copy.deepcopy(layer) for _ in range(n_layers)])

    def forward(
        self,
        hidden_states,
        tower_embeddings,
        position_embedding,
        attention_mask,
        output_all_encoded_layers=True,
    ):
        all_encoder_layers = []
        for layer_module in self.layers:
            hidden_states = layer_module(
                hidden_states, tower_embeddings, position_embedding, attention_mask
            )
            if output_all_encoded_layers:
                all_encoder_layers.append(hidden_states)
        if not output_all_encoded_layers:
            all_encoder_layers.append(hidden_states)
        return all_encoder_layers


# ---------------------------------------------------------------------------
# Public model
# ---------------------------------------------------------------------------


class DIFSASRec(SequentialRecommender):
    r"""
    DIFSASRec extends SASRec by *decoupling* item-content and position attention
    scores so that each information source independently shapes the attention
    distribution without interference.

    When ``context_fields`` and ``selected_features`` are both empty (default)
    the model behaves as a SASRec variant with decoupled item / position
    attention.  Side information is added as extra decoupled towers in the
    attention mechanism, from either of two sources:

    - ``selected_features``: item features of type ``TOKEN`` / ``TOKEN_SEQ``
      (or ``FLOAT`` / ``FLOAT_SEQ`` listed in ``numerical_features``), each with
      its own learnable embedding of size ``attribute_hidden_size`` (embedded
      through ``FeatureSeqEmbLayer`` and ``pooling_mode``, as in SASRecF).
    - ``context_fields``: ``FLOAT`` / ``FLOAT_SEQ`` item feature fields holding
      pre-computed embeddings (e.g. LLM-extracted features stored in the
      ``.item`` file).

    With ``loss_type: CE``, setting ``attribute_predictor`` to ``linear`` or
    ``MLP`` adds the Auxiliary Attribute Prediction (AAP) loss: every
    ``TOKEN`` / ``TOKEN_SEQ`` entry of ``selected_features`` is predicted from the
    sequence representation, with its loss weighted by the matching ``lamdas``
    entry and added to the cross-entropy loss.

    NOTE:
        Context embeddings are frozen during training — only the lightweight
        compression MLP that maps them into the attention space is learned.
    """

    def __init__(self, config, dataset):
        super(DIFSASRec, self).__init__(config, dataset)

        # -- architecture --
        self.n_layers = config["n_layers"]
        self.n_heads = config["n_heads"]
        self.hidden_size = config["hidden_size"]
        self.inner_size = config["inner_size"]
        self.hidden_dropout_prob = config["hidden_dropout_prob"]
        self.attn_dropout_prob = config["attn_dropout_prob"]
        self.hidden_act = config["hidden_act"]
        self.layer_norm_eps = config["layer_norm_eps"]
        self.initializer_range = config["initializer_range"]
        self.dif_fusion_type = config["dif_fusion_type"]
        self.lamdas = config["lamdas"]
        self.attribute_predictor = config["attribute_predictor"]
        self.loss_type = config["loss_type"]

        # -- optional context --
        self.context_fields = config["context_fields"] or []
        self.context_compression_ratio = config["context_compression_ratio"]

        # -- optional categorical / standard item features (TOKEN, TOKEN_SEQ, ...) --
        self.selected_features = list(config["selected_features"] or [])
        self.pooling_mode = config["pooling_mode"]
        self.device = config["device"]
        attribute_hidden_size = config["attribute_hidden_size"]
        if isinstance(attribute_hidden_size, int):
            attribute_hidden_size = [attribute_hidden_size] * len(
                self.selected_features
            )
        self.attribute_hidden_size = list(attribute_hidden_size)
        if len(self.attribute_hidden_size) < len(self.selected_features):
            raise ValueError(
                "attribute_hidden_size must give one size per entry of selected_features"
            )
        overlap = set(self.selected_features) & set(self.context_fields)
        if overlap:
            raise ValueError(
                f"{sorted(overlap)} appear in both selected_features and context_fields"
            )

        # -- Auxiliary Attribute Prediction (AAP), as in AIM-SE/DIF-SR sasrecd.py --
        if self.attribute_predictor not in ("", "not", "linear", "MLP"):
            raise ValueError(
                "attribute_predictor must be one of '', 'not', 'linear', 'MLP'; "
                f"got {self.attribute_predictor!r}"
            )
        self.use_aap = self.attribute_predictor in ("linear", "MLP")
        if self.use_aap:
            if self.loss_type != "CE":
                raise ValueError(
                    "attribute_predictor is only supported with loss_type 'CE'; "
                    f"got loss_type {self.loss_type!r}."
                )
            if not self.selected_features:
                raise ValueError(
                    "attribute_predictor requires selected_features (AAP predicts "
                    "the attributes of the target item)."
                )
            if len(self.lamdas) < len(self.selected_features):
                raise ValueError("lamdas must give one weight per selected feature")
        self._validate_selected_features(dataset)

        # -- core embeddings --
        self.item_embedding = nn.Embedding(
            self.n_items, self.hidden_size, padding_idx=0
        )
        self.position_embedding = nn.Embedding(self.max_seq_length, self.hidden_size)

        # -- context lookup tables + compression MLPs (one per field) --
        self.context_lookup = nn.ModuleDict()
        self.context_compress = nn.ModuleDict()
        tower_hidden_sizes = {}

        for field in self.context_fields:
            item_feat = getattr(dataset, "item_feat", None)
            if item_feat is None or field not in item_feat:
                raise ValueError(
                    f"context_fields: '{field}' not found in the item features "
                    f"(.item file) of the dataset."
                )
            ftype = dataset.field2type[field]
            if ftype not in (FeatureType.FLOAT, FeatureType.FLOAT_SEQ):
                raise ValueError(
                    f"context_fields: '{field}' has type {ftype!r}; "
                    f"expected FLOAT or FLOAT_SEQ."
                )

            feat_data = dataset.item_feat[field].float()  # [n_items] or [n_items, D]
            if feat_data.dim() == 1:
                feat_data = feat_data.unsqueeze(-1)
            feat_dim = feat_data.shape[-1]
            compressed_dim = max(1, int(feat_dim * self.context_compression_ratio))

            # Placeholder embedding — weights overwritten after _init_weights
            self.context_lookup[field] = nn.Embedding(
                self.n_items, feat_dim, padding_idx=0
            )
            self.context_compress[field] = nn.Sequential(
                nn.Linear(feat_dim, compressed_dim),
                nn.ReLU(),
                nn.LayerNorm(compressed_dim),
            )
            tower_hidden_sizes[field] = compressed_dim

        # -- categorical feature towers (learned embeddings, as in SASRecF / DIF-SR) --
        self.feature_embed_layer_list = nn.ModuleList()
        for feature, size in zip(self.selected_features, self.attribute_hidden_size):
            self.feature_embed_layer_list.append(
                FeatureSeqEmbLayer(
                    dataset, size, [feature], self.pooling_mode, self.device
                )
            )
            tower_hidden_sizes[feature] = size

        # -- AAP heads: one per selected feature (config checked above) --
        if self.use_aap:
            self.n_attributes = {
                f: len(dataset.field2token_id[f]) for f in self.selected_features
            }
            self.ap = nn.ModuleList()
            for f in self.selected_features:
                self.ap.append(self._build_attribute_predictor(self.n_attributes[f]))

        # -- DIF transformer encoder --
        self.dif_encoder = _DIFTransformerEncoder(
            n_layers=self.n_layers,
            n_heads=self.n_heads,
            hidden_size=self.hidden_size,
            tower_hidden_sizes=tower_hidden_sizes,
            inner_size=self.inner_size,
            hidden_dropout_prob=self.hidden_dropout_prob,
            attn_dropout_prob=self.attn_dropout_prob,
            hidden_act=self.hidden_act,
            layer_norm_eps=self.layer_norm_eps,
            fusion_type=self.dif_fusion_type,
            max_len=self.max_seq_length,
        )

        self.LayerNorm = nn.LayerNorm(self.hidden_size, eps=self.layer_norm_eps)
        self.dropout = nn.Dropout(self.hidden_dropout_prob)

        if self.loss_type == "BPR":
            self.loss_fct = BPRLoss()
        elif self.loss_type == "CE":
            self.loss_fct = nn.CrossEntropyLoss()
            self.attribute_loss_fct = nn.BCEWithLogitsLoss(reduction="none")
        else:
            raise NotImplementedError("Make sure 'loss_type' in ['BPR', 'CE']!")

        # General weight init first …
        self.apply(self._init_weights)
        self.other_parameter_name = ["feature_embed_layer_list"]

        # … then overwrite context lookup weights with pre-computed features and freeze
        for field in self.context_fields:
            feat_data = dataset.item_feat[field].float()
            if feat_data.dim() == 1:
                feat_data = feat_data.unsqueeze(-1)
            self.context_lookup[field].weight.data.copy_(feat_data)
            # _fill_nan fills the [PAD] row with the column mean; restore zeros
            self.context_lookup[field].weight.data[0].zero_()
            self.context_lookup[field].weight.requires_grad = False

    def _validate_selected_features(self, dataset):
        """Fail early, with a clear message, on unusable ``selected_features``."""
        if not self.selected_features:
            return
        item_feat = getattr(dataset, "item_feat", None)
        categorical = (FeatureType.TOKEN, FeatureType.TOKEN_SEQ)
        numerical = (FeatureType.FLOAT, FeatureType.FLOAT_SEQ)
        for feature in self.selected_features:
            if item_feat is None or feature not in item_feat:
                raise ValueError(
                    f"selected_features: '{feature}' is not an item feature "
                    f"(it must be a column of the .item file)."
                )
            ftype = dataset.field2type[feature]
            if ftype in categorical:
                continue
            if self.use_aap:
                raise ValueError(
                    f"selected_features: '{feature}' has type {ftype!r}; attribute "
                    f"prediction needs TOKEN or TOKEN_SEQ features."
                )
            # FeatureSeqEmbLayer only embeds FLOAT / FLOAT_SEQ listed here
            if ftype in numerical and feature in dataset.config["numerical_features"]:
                continue
            raise ValueError(
                f"selected_features: '{feature}' has type {ftype!r}; expected TOKEN, "
                f"TOKEN_SEQ, or a FLOAT / FLOAT_SEQ field listed in "
                f"numerical_features. (Frozen pre-computed vectors go in "
                f"context_fields.)"
            )

    def _build_attribute_predictor(self, n_attributes):
        """One AAP head: sequence representation -> logits over an attribute's classes."""
        if self.attribute_predictor == "linear":
            return nn.Linear(self.hidden_size, n_attributes)
        # LayerNorm rather than BatchNorm: the last training batch can hold a single
        # sequence (drop_last=False), which BatchNorm1d rejects in training mode.
        return nn.Sequential(
            nn.Linear(self.hidden_size, self.hidden_size),
            nn.LayerNorm(self.hidden_size, eps=self.layer_norm_eps),
            nn.ReLU(),
            nn.Linear(self.hidden_size, n_attributes),
        )

    def _init_weights(self, module):
        """Initialize the weights"""
        if isinstance(module, (nn.Linear, nn.Embedding)):
            module.weight.data.normal_(mean=0.0, std=self.initializer_range)
        elif isinstance(module, nn.LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)
        if isinstance(module, nn.Linear) and module.bias is not None:
            module.bias.data.zero_()

    def _get_tower_embeddings(self, item_seq):
        """Look up and compress context features for each position in the sequence."""
        tower_embeddings = {}
        for field in self.context_fields:
            feat_seq = self.context_lookup[field](item_seq)  # [B, L, feat_dim]
            B, L, D = feat_seq.shape
            compressed = self.context_compress[field](feat_seq.view(B * L, D))
            tower_embeddings[field] = compressed.view(B, L, -1)
        for feature, embed_layer in zip(
            self.selected_features, self.feature_embed_layer_list
        ):
            sparse_embedding, dense_embedding = embed_layer(None, item_seq)
            embedding = sparse_embedding["item"]
            if embedding is None:
                embedding = dense_embedding["item"]
            tower_embeddings[feature] = embedding.squeeze(-2)  # [B, L, size]
        return tower_embeddings

    def forward(self, item_seq, item_seq_len):
        position_ids = torch.arange(
            item_seq.size(1), dtype=torch.long, device=item_seq.device
        )
        position_ids = position_ids.unsqueeze(0).expand_as(item_seq)
        position_embedding = self.position_embedding(position_ids)

        item_emb = self.item_embedding(item_seq)
        input_emb = item_emb  # position stays decoupled (used only in attention)
        input_emb = self.LayerNorm(input_emb)
        input_emb = self.dropout(input_emb)

        tower_embeddings = self._get_tower_embeddings(item_seq)
        extended_attention_mask = self.get_attention_mask(item_seq)

        encoder_outputs = self.dif_encoder(
            hidden_states=input_emb,
            tower_embeddings=tower_embeddings,
            position_embedding=position_embedding,
            attention_mask=extended_attention_mask,
            output_all_encoded_layers=True,
        )
        output = encoder_outputs[-1]
        seq_output = self.gather_indexes(output, item_seq_len - 1)
        return seq_output  # [B, H]

    def _attribute_loss(self, seq_output, interaction):
        """Auxiliary attribute prediction loss (multi-label BCE per feature).

        Predicts every selected attribute of the target item from the sequence
        representation. Column 0 (the ``[PAD]`` class) is excluded from the mean,
        and sequence-valued attributes are multi-hot encoded (summed over tokens).
        """
        total = 0
        for i, (feature, predictor) in enumerate(zip(self.selected_features, self.ap)):
            logits = predictor(seq_output)  # [B, n_attributes]
            labels = nn.functional.one_hot(
                interaction[feature].long(), num_classes=self.n_attributes[feature]
            )
            if labels.dim() > 2:  # TOKEN_SEQ -> binary multi-hot
                # duplicate tokens would sum to >= 2, which is not a valid BCE target
                labels = labels.sum(dim=1).clamp(max=1)
            labels = labels.float()
            loss = self.attribute_loss_fct(logits, labels)
            total = total + self.lamdas[i] * torch.mean(loss[:, 1:])  # skip padding
        return total

    def calculate_loss(self, interaction):
        item_seq = interaction[self.ITEM_SEQ]
        item_seq_len = interaction[self.ITEM_SEQ_LEN]
        seq_output = self.forward(item_seq, item_seq_len)
        pos_items = interaction[self.POS_ITEM_ID]

        if self.loss_type == "BPR":
            neg_items = interaction[self.NEG_ITEM_ID]
            pos_items_emb = self.item_embedding(pos_items)
            neg_items_emb = self.item_embedding(neg_items)
            pos_score = torch.sum(seq_output * pos_items_emb, dim=-1)  # [B]
            neg_score = torch.sum(seq_output * neg_items_emb, dim=-1)  # [B]
            return self.loss_fct(pos_score, neg_score)
        else:  # CE
            test_item_emb = self.item_embedding.weight
            logits = torch.matmul(seq_output, test_item_emb.transpose(0, 1))
            loss = self.loss_fct(logits, pos_items)
            if self.use_aap:
                loss = loss + self._attribute_loss(seq_output, interaction)
            return loss

    def predict(self, interaction):
        item_seq = interaction[self.ITEM_SEQ]
        item_seq_len = interaction[self.ITEM_SEQ_LEN]
        test_item = interaction[self.ITEM_ID]
        seq_output = self.forward(item_seq, item_seq_len)
        test_item_emb = self.item_embedding(test_item)
        scores = torch.mul(seq_output, test_item_emb).sum(dim=1)  # [B]
        return scores

    def full_sort_predict(self, interaction):
        item_seq = interaction[self.ITEM_SEQ]
        item_seq_len = interaction[self.ITEM_SEQ_LEN]
        seq_output = self.forward(item_seq, item_seq_len)
        test_items_emb = self.item_embedding.weight
        scores = torch.matmul(
            seq_output, test_items_emb.transpose(0, 1)
        )  # [B, n_items]
        return scores

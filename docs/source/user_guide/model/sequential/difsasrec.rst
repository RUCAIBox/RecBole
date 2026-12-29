DIFSASRec
===========

Introduction
---------------------

`[paper] <https://arxiv.org/abs/2204.11046>`_

**Title:** Decoupled Side Information Fusion for Sequential Recommendation

**Authors:** Yueqi Xie, Peilin Zhou, Sunghun Kim

**Abstract:**  Side information fusion for sequential recommendation (SR) aims to effectively leverage various side information to enhance the performance of next-item prediction. Most state-of-the-art methods build on self-attention networks and focus on exploring various solutions to integrate the item embedding and side information embeddings before the attention layer. However, our analysis shows that the early integration of various types of embeddings limits the expressiveness of attention matrices due to a rank bottleneck and constrains the flexibility of gradients. Also, it involves mixed correlations among the different heterogeneous information resources, which brings extra disturbance to attention calculation. Motivated by this, we propose Decoupled Side Information Fusion for Sequential Recommendation (DIF-SR), which moves the side information from the input to the attention layer and decouples the attention calculation of various side information and item representation. We theoretically and empirically show that the proposed solution allows higher-rank attention matrices and flexible gradients to enhance the modeling capacity of side information fusion. Also, auxiliary attribute predictors are proposed to further activate the beneficial interaction between side information and item representation learning. Extensive experiments on four real-world datasets demonstrate that our proposed solution stably outperforms state-of-the-art SR models. Further studies show that our proposed solution can be readily incorporated into current attention-based SR models and significantly boost performance.

For the architecture of DIF-SR, see the overview figure in the `paper <https://arxiv.org/abs/2204.11046>`_.

Running with RecBole
-------------------------

DIFSASRec decouples the attention scores of the item embedding, the position embedding and every
side-information source, and fuses them before the softmax. Side information can come from two places:

- ``selected_features``: standard item features of the ``.item`` file (``token``, ``token_seq``, ...),
  embedded with a learnable embedding table, as in ``SASRecF`` and ``FDSA``.
- ``context_fields``: ``float`` / ``float_seq`` item features (for example pre-computed text embeddings).
  These are kept frozen and only a small compression MLP is trained.

With both lists empty the model is a SASRec variant with decoupled item / position attention.

**Model Hyper-Parameters:**

- ``hidden_size (int)`` : The number of features in the hidden state. It is also the initial embedding size of items. Defaults to ``64``.
- ``inner_size (int)`` : The inner hidden size in feed-forward layer. Defaults to ``256``.
- ``n_layers (int)`` : The number of transformer layers in transformer encoder. Defaults to ``2``.
- ``n_heads (int)`` : The number of attention heads for multi-head attention layer. Defaults to ``2``.
- ``hidden_dropout_prob (float)`` : The probability of an element to be zeroed. Defaults to ``0.5``.
- ``attn_dropout_prob (float)`` : The probability of an attention score to be zeroed. Defaults to ``0.5``.
- ``hidden_act (str)`` : The activation function in feed-forward layer. Defaults to ``'gelu'``. Range in ``['gelu', 'relu', 'swish', 'tanh', 'sigmoid']``.
- ``layer_norm_eps (float)`` : A value added to the denominator for numerical stability. Defaults to ``1e-12``.
- ``initializer_range (float)`` : The standard deviation for normal initialization. Defaults to ``0.02``.
- ``dif_fusion_type (str)`` : How the item, position and side-information attention scores are fused before the softmax. Defaults to ``'sum'``. Range in ``['sum', 'concat', 'gate']``.
- ``selected_features (list of str)`` : Item feature fields used as extra decoupled attention sources, each with its own learnable embedding. Must be item features of type ``token`` / ``token_seq`` (or ``float`` / ``float_seq`` listed in ``numerical_features``); with ``attribute_predictor`` enabled, ``token`` / ``token_seq`` only. Defaults to ``[]``.
- ``pooling_mode (str)`` : The intra-feature pooling mode for sequence-valued features. Defaults to ``'mean'``. Range in ``['mean', 'max', 'sum']``.
- ``attribute_hidden_size (list of int)`` : The embedding size of each entry of ``selected_features``. Defaults to ``[64]``.
- ``context_fields (list of str)`` : ``FLOAT`` / ``FLOAT_SEQ`` item feature fields used as frozen, pre-computed side information. Defaults to ``[]``.
- ``context_compression_ratio (float)`` : The compression ratio applied to the feature dimension of each ``context_fields`` entry. Defaults to ``0.5``.
- ``attribute_predictor (str)`` : The auxiliary attribute prediction (AAP) head put on the sequence representation. ``''`` or ``'not'`` disables it. Requires ``selected_features`` and ``loss_type='CE'``. Defaults to ``''``. Range in ``['', 'not', 'linear', 'MLP']``.
- ``lamdas (list of float)`` : The weight of the AAP loss of each entry of ``selected_features``. Defaults to ``[0.1]``.
- ``loss_type (str)`` : The type of loss function. If it is set to ``'CE'``, the training task is regarded as a multi-classification task and the target item is the ground truth. In this way, negative sampling is not needed. If it is set to ``'BPR'``, the training task will be optimized in the pair-wise way, which maximizes the difference between the positive item and the negative one. In this way, negative sampling is necessary, such as setting ``--train_neg_sample_args="{'distribution': 'uniform', 'sample_num': 1}"``. Defaults to ``'CE'``. Range in ``['BPR', 'CE']``.


**A Running Example:**

Write the following code to a python file, such as `run.py`

.. code:: python

   from recbole.quick_start import run_recbole

   parameter_dict = {
      'train_neg_sample_args': None,
      'load_col': {
         'inter': ['user_id', 'item_id', 'rating', 'timestamp'],
         'item': ['item_id', 'class'],
      },
      'selected_features': ['class'],
      'attribute_hidden_size': [64],
      'attribute_predictor': 'linear',
      'lamdas': [0.1],
   }

   run_recbole(model='DIFSASRec', dataset='ml-100k', config_dict=parameter_dict)

And then:

.. code:: bash

   python run.py

Tuning Hyper Parameters
-------------------------

If you want to use ``HyperTuning`` to tune hyper parameters of this model, you can copy the following settings and name it as ``hyper.test``.

.. code:: bash

   dif_fusion_type choice ['sum','concat','gate']
   lamdas choice [[0.1],[1.0],[10.0]]
   attribute_hidden_size choice [[32],[64]]

Note that we just provide these hyper parameter ranges for reference only, and we can not guarantee that they are the optimal range of this model.

Then, with the source code of RecBole (you can download it from GitHub), you can run the ``run_hyper.py`` to tuning:

.. code:: bash

	python run_hyper.py --model=[model_name] --dataset=[dataset_name] --config_files=[config_files_path] --params_file=hyper.test

For more details about Parameter Tuning, refer to :doc:`../../../user_guide/usage/parameter_tuning`.


If you want to change parameters, dataset or evaluation settings, take a look at

- :doc:`../../../user_guide/config_settings`
- :doc:`../../../user_guide/data_intro`
- :doc:`../../../user_guide/train_eval_intro`
- :doc:`../../../user_guide/usage`

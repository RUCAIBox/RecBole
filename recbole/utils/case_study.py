# @Time   : 2020/12/25
# @Author : Yushuo Chen
# @Email  : chenyushuo@ruc.edu.cn

# UPDATE
# @Time   : 2020/12/25
# @Author : Yushuo Chen
# @email  : chenyushuo@ruc.edu.cn

"""
recbole.utils.case_study
#####################################
"""

import numpy as np
import torch

from recbole.data.interaction import Interaction


def _latest_indices(dataset, uid_series):
    """Select one test row per request, breaking timestamp ties by last row."""
    if dataset.time_field not in dataset.inter_feat:
        raise ValueError("latest_only requires TIME_FIELD in the test data.")
    users = dataset.inter_feat[dataset.uid_field].numpy()
    times = dataset.inter_feat[dataset.time_field].numpy()
    if not np.isfinite(times).all():
        raise ValueError("latest_only requires finite TIME_FIELD values.")
    order = np.lexsort((times, users))
    requested = uid_series.numpy()
    positions = np.searchsorted(users[order], requested, side="right") - 1
    if (positions < 0).any() or not np.array_equal(users[order[positions]], requested):
        raise ValueError("Every requested user must have a test history.")
    return torch.from_numpy(order[positions])


@torch.no_grad()
def full_sort_scores(uid_series, model, test_data, device=None, *, latest_only=False):
    """Calculate the scores of all items for each user in uid_series.

    Note:
        Padding is masked for all models. History items are masked for
        non-sequential models.

    Args:
        uid_series (numpy.ndarray or list): User id series.
        model (AbstractRecommender): Model to predict.
        test_data (FullSortEvalDataLoader): The test_data of model.
        device (torch.device, optional): The device which model will run on. Defaults to ``None``.
            Note: ``device=None`` is equivalent to ``device=torch.device('cpu')``.
        latest_only (bool): For sequential data, score only the last test history
            per requested user by TIME_FIELD, breaking ties by last dataset row.
            Requires a test history for each user. Defaults to scoring all matching
            histories in request order.

    Returns:
        torch.Tensor: the scores of all items for each user in uid_series.
    """
    device = device or torch.device("cpu")
    uid_series = torch.tensor(uid_series)
    uid_field = test_data.dataset.uid_field
    dataset = test_data.dataset
    model.eval()

    if not test_data.is_sequential:
        input_interaction = dataset.join(Interaction({uid_field: uid_series}))
        history_item = test_data.uid2history_item[list(uid_series)]
        history_row = torch.cat(
            [torch.full_like(hist_iid, i) for i, hist_iid in enumerate(history_item)]
        )
        history_col = torch.cat(list(history_item))
        history_index = history_row, history_col
    else:
        if latest_only:
            index = _latest_indices(dataset, uid_series)
        else:
            _, index = (dataset.inter_feat[uid_field] == uid_series[:, None]).nonzero(
                as_tuple=True
            )
        input_interaction = test_data.transform(dataset, dataset[index])
        history_index = None

    # Get scores of all items
    input_interaction = input_interaction.to(device)
    try:
        scores = model.full_sort_predict(input_interaction)
    except NotImplementedError:
        num_rows = len(input_interaction)
        input_interaction = input_interaction.repeat_interleave(dataset.item_num)
        input_interaction.update(dataset.get_item_feature().to(device).repeat(num_rows))
        scores = model.predict(input_interaction)

    scores = scores.view(-1, dataset.item_num)
    scores[:, 0] = -np.inf  # set scores of [pad] to -inf
    if history_index is not None:
        scores[history_index] = -np.inf  # set scores of history items to -inf

    return scores


def full_sort_topk(uid_series, model, test_data, k, device=None, *, latest_only=False):
    """Calculate the top-k items' scores and ids for each user in uid_series.

    Note:
        Padding is masked for all models. History items are masked for
        non-sequential models.

    Args:
        uid_series (numpy.ndarray): User id series.
        model (AbstractRecommender): Model to predict.
        test_data (FullSortEvalDataLoader): The test_data of model.
        k (int): The top-k items.
        device (torch.device, optional): The device which model will run on. Defaults to ``None``.
            Note: ``device=None`` is equivalent to ``device=torch.device('cpu')``.
        latest_only (bool): For sequential data, select one history per requested
            user as in full_sort_scores. Defaults to all matching test histories.

    Returns:
        tuple:
            - topk_scores (torch.Tensor): The scores of topk items.
            - topk_index (torch.Tensor): The index of topk items, which is also the internal ids of items.
    """
    scores = full_sort_scores(
        uid_series, model, test_data, device, latest_only=latest_only
    )
    return torch.topk(scores, k)

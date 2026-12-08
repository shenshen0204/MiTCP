from collections import defaultdict
import logging
from typing import Dict, List

# from predict import predict
# 修改:
from chemprop.train.predict import predict

from chemprop.data import MoleculeDataLoader, StandardScaler
from model import MoleculeModel
from chemprop.train import get_metric_func


# 做什么: 拿现成的预测表算指标。先滤掉标签缺失的位置, 再按"每个基因一条序列"逐个算指标。
# 输入: preds/targets 均为 list of list, 缺失目标为 None; num_tasks=978; metrics 如 ["rmse"]。
# 输出: dict, 每个指标 -> 长度 978 的列表(每个基因一个值, 某些位置可能是 nan)。
# shape: preds/targets 进来是 (data_size, 978); 内部先转置成 (978, data_size) 再逐基因计算。
def evaluate_predictions(
    preds: List[List[float]],
    targets: List[List[float]],
    num_tasks: int,
    metrics: List[str],
    dataset_type: str,
    gt_targets: List[List[bool]] = None,
    lt_targets: List[List[bool]] = None,
    logger: logging.Logger = None,
) -> Dict[str, List[float]]:
    """
    Evaluates predictions using a metric function after filtering out invalid targets.

    :param preds: A list of lists of shape :code:`(data_size, num_tasks)` with model predictions.
    :param targets: A list of lists of shape :code:`(data_size, num_tasks)` with targets.
    :param num_tasks: Number of tasks.
    :param metrics: A list of names of metric functions.
    :param dataset_type: Dataset type.
    :param gt_targets: A list of lists of booleans indicating whether the target is an inequality rather than a single value.
    :param lt_targets: A list of lists of booleans indicating whether the target is an inequality rather than a single value.
    :param logger: A logger to record output.
    :return: A dictionary mapping each metric in :code:`metrics` to a list of values for each task.
    """
    # Q:targets代表什么呢？data_size代表什么呢？他们的shape为什么是(data_size, num_tasks)？
    # A: targets = 真实标签, 即每个数据点在每个任务上的目标值; 本项目中任务=基因,
    #    所以每行是一个 978 维 CTP 向量(num_tasks = 978), 由 evaluate():150 从 data_loader.targets 传入
    #    (list of list, 不是 tensor, 缺失目标为 None)。
    #    data_size = 参与评估的数据点个数, 即样本/分子数, 也等于 len(preds)。
    #    为什么是 (data_size, num_tasks): 它就是一张二维表, 行=数据点(分子), 列=任务(基因);
    #    preds 和 targets 按同一数据点顺序一一对齐, 便于逐行逐列(逐基因)比较。
    #    注意 :49-57 会按任务重排成 (num_tasks, data_size) 再逐基因算指标。

    # 日志
    info = logger.info if logger is not None else print

    # 字典 metrics
    metric_to_func = {metric: get_metric_func(metric) for metric in metrics}

    if len(preds) == 0:  # Robast
        return {metric: [float("nan")] * num_tasks for metric in metrics}

    # Filter out empty targets for most data types, excluding dataset_type spectra
    # valid_preds and valid_targets have shape (num_tasks, data_size)
    # 把每一列非空值取出，但是为什么呢？
    if dataset_type != "spectra":
        valid_preds = [[] for _ in range(num_tasks)]
        valid_targets = [[] for _ in range(num_tasks)]
        for i in range(num_tasks):  # 遍历每个基因
            for j in range(len(preds)):  # 遍历每个分子
                if (
                    targets[j][i] is not None
                ):  # Skip those without targets, shape:(data_size(j), num_tasks(i))
                    valid_preds[i].append(preds[j][i])
                    valid_targets[i].append(targets[j][i])
    # 效果是把 (data_size, num_tasks) 转成 (num_tasks, data_size)，并且丢掉标签缺失的位置。
    # 之后每个任务是一条独立的"预测序列 vs 标签序列"。

    # Compute metric. Spectra loss calculated for all tasks together, others calculated for tasks individually.
    results = defaultdict(list)
    if dataset_type == "spectra":
        # spectra 类型整表当一个整体算，不逐任务。
        for metric, metric_func in metric_to_func.items():
            results[metric].append(metric_func(preds, targets))
    else:
        for i in range(num_tasks):
            # Skip if all targets or preds are identical, otherwise we'll crash during classification
            # 若所有目标值或预测值完全相同则跳过，否则分类过程中会崩溃
            if dataset_type == "classification":
                nan = False
                if all(target == 0 for target in valid_targets[i]) or all(
                    target == 1 for target in valid_targets[i]
                ):  # 某任务标签全 0 或全 1 时，MCC/AUC 会错误
                    nan = True
                    info("Warning: Found a task with targets all 0s or all 1s")
                if all(pred == 0 for pred in valid_preds[i]) or all(
                    pred == 1 for pred in valid_preds[i]
                ):
                    nan = True
                    info("Warning: Found a task with predictions all 0s or all 1s")

                if nan:
                    for metric in metrics:
                        results[metric].append(float("nan"))  # 0.0或1.0
                    continue

            if len(valid_targets[i]) == 0:  # 任务全空则跳过
                continue

            for metric, metric_func in metric_to_func.items():
                # 多分类交叉熵
                if dataset_type == "multiclass" and metric == "cross_entropy":
                    results[metric].append(
                        metric_func(
                            valid_targets[i],
                            valid_preds[i],
                            labels=list(range(len(valid_preds[i][0]))),
                            # Q:疑惑？这好像是个标量
                            # A:对regression和classification任务来说是标量
                            # A:但对multiclass,valid_preds[j][i]是list[float]
                        )
                    )
                elif metric in [
                    "bounded_rmse",
                    "bounded_mse",
                    "bounded_mae",
                ]:  # bounded_*
                    results[metric].append(
                        metric_func(
                            valid_targets[i],
                            valid_preds[i],
                            gt_targets[i],
                            lt_targets[i],
                        )
                    )
                else:
                    results[metric].append(
                        metric_func(valid_targets[i], valid_preds[i])
                    )

    results = dict(results)

    return results


# 做什么: 评估一个(或一组)模型的封装: 先 predict() 得到预测, 再交给 evaluate_predictions 算指标。
# 输入: model(MoleculeModel, 已 eval)、data_loader(MoleculeDataLoader)、num_tasks=978、metrics、scaler。
# 输出: 同 evaluate_predictions 的 dict。
# shape: data_loader 内每个 batch (batch, 978); preds 汇总成 (data_size, 978) 的 list。
def evaluate(
    model: MoleculeModel,
    data_loader: MoleculeDataLoader,
    num_tasks: int,
    metrics: List[str],
    dataset_type: str,
    scaler: StandardScaler = None,
    logger: logging.Logger = None,
) -> Dict[str, List[float]]:
    """
    Evaluates an ensemble of models on a dataset by making predictions and then evaluating the predictions.

    :param model: A :class:`~chemprop.models.model.MoleculeModel`.
    :param data_loader: A :class:`~chemprop.data.data.MoleculeDataLoader`.
    :param num_tasks: Number of tasks.
    :param metrics: A list of names of metric functions.
    :param dataset_type: Dataset type.
    :param scaler: A :class:`~chemprop.features.scaler.StandardScaler` object fit on the training targets.
    :param logger: A logger to record output.
    :return: A dictionary mapping each metric in :code:`metrics` to a list of values for each task.

    """
    # Inequality targets only need for evaluation of certain regression metrics
    if any(m in metrics for m in ["bounded_rmse", "bounded_mse", "bounded_mae"]):
        gt_targets = data_loader.gt_targets
        lt_targets = data_loader.lt_targets
    else:
        gt_targets = None
        lt_targets = None

    # A: 这行是"用模型在 data_loader 上批量推理拿预测", 不是训练, 不更新任何参数。
    #    predict() 内部: model.eval() 关 dropout -> torch.no_grad() 不建图 -> 逐 batch 调 model.forward
    #    -> 每个 batch 用 scaler.inverse_transform 还原原始 CTP 量纲 -> 汇总成 (data_size, 978) 的 list。
    #
    #    对比"直接调 model(batch)"(只做一次前向): 直接调用只给你"一个 batch 的张量", 其余全要自己做:
    #      1) 忘了 model.eval() 时 dropout 仍生效, 同一输入两次结果不同, 指标会偏乐观;
    #      2) 不套 no_grad 时 batch_preds 带着 grad_fn, 循环里一直攒着, 计算图和显存越积越多;
    #      3) 要自己写 for batch in data_loader、按顺序拼接、搬到 CPU、转成 list;
    #      4) 输出还在标准化空间(z-score), 要自己 scaler.inverse_transform 才是真实 CTP;
    #      5) 还要保证拼接顺序和 targets 的行顺序一致, 否则指标算错。
    #    predict() 就是把这 5 件事封装好: 一次调用, 返回与 targets 逐行对齐的 list of list。
    #    代价是拿不到中间张量; 所以训练/调试单个 batch 时仍直接调 model(见 train.py),
    #    那里需要梯度、需要 dropout、需要看 preds/loss 中间值。
    preds = predict(model=model, data_loader=data_loader, scaler=scaler)

    results = evaluate_predictions(
        preds=preds,
        targets=data_loader.targets,
        num_tasks=num_tasks,
        metrics=metrics,
        dataset_type=dataset_type,
        logger=logger,
        gt_targets=gt_targets,
        lt_targets=lt_targets,
    )

    return results

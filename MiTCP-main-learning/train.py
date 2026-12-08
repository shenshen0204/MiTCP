import logging
from typing import Callable

from tensorboardX import SummaryWriter
import torch
import torch.nn as nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import _LRScheduler
from tqdm import tqdm

from chemprop.args import TrainArgs
from chemprop.data import MoleculeDataLoader, MoleculeDataset
from model import MoleculeModel
from chemprop.nn_utils import compute_gnorm, compute_pnorm, NoamLR


# train: 跑一个 epoch(完整遍历一次训练集)。
# 每步顺序: 取 batch 张量 -> 前向 -> 算 loss(带 mask) -> 反向 -> 更新参数 -> 记录指标
# 注意: 本文件是 chemprop 原版 train.py 的直接复制, 唯一改动是 import 换成本项目的 model;
#       真正属于 MiTCP 的东西在 model.py 和 loss_functions.py, 这里只是通用训练循环
def train(
    model: MoleculeModel,
    data_loader: MoleculeDataLoader,
    loss_func: Callable,
    optimizer: Optimizer,
    scheduler: _LRScheduler,
    args: TrainArgs,
    n_iter: int = 0,
    logger: logging.Logger = None,
    writer: SummaryWriter = None,
) -> int:
    """
    Trains a model for an epoch.

    :param model: A :class:`~chemprop.models.model.MoleculeModel`.
    :param data_loader: A :class:`~chemprop.data.data.MoleculeDataLoader`.
    :param loss_func: Loss function.
    :param optimizer: An optimizer.
    :param scheduler: A learning rate scheduler.
    :param args: A :class:`~chemprop.args.TrainArgs` object containing arguments for training the model.
    :param n_iter: The number of iterations (training examples) trained on so far.
    :param logger: A logger for recording output.
    :param writer: A tensorboardX SummaryWriter.
    :return: The total number of iterations (training examples) trained on so far.
    """
    debug = logger.debug if logger is not None else print

    # 切到训练模式: 让 dropout 生效; 与推理前的 model.eval() 对应
    model.train()
    loss_sum = iter_count = 0

    for batch in tqdm(data_loader, total=len(data_loader), leave=False):
        # 从 batch 里取出: 分子图 / 标签 / 标签是否存在(mask) / 可选特征(本项目为 None)
        # Prepare batch
        batch: MoleculeDataset

        (
            mol_batch,
            features_batch,
            target_batch,
            mask_batch,
            atom_descriptors_batch,
            atom_features_batch,
            bond_features_batch,
            data_weights_batch,
        ) = (
            batch.batch_graph(),
            batch.features(),
            batch.targets(),
            batch.mask(),
            batch.atom_descriptors(),
            batch.atom_features(),
            batch.bond_features(),
            batch.data_weights(),
        )

        # 【重点】mask[i][g]=True 表示第 i 个样本的第 g 个基因有真实标签;
        # 它决定后面 loss 只在"有标签的位置"上计算(见下方 loss = loss.sum() / mask.sum())
        mask = torch.tensor(mask_batch, dtype=torch.bool)  # shape(batch, tasks)

        # 【重点】None(缺失标签)先临时填 0, 只是为了能转成 tensor;
        # 这些位置不会影响最终 loss, 因为稍后乘上 mask 会把它们的贡献清零
        targets = torch.tensor(
            [[0 if x is None else x for x in tb] for tb in target_batch]
        )  # shape(batch, tasks)

        # 两类权重: target_weights(每个基因的权重) 和 data_weights(每个样本的权重);
        # 本项目都未配置, 全为 1, 相当于"乘 1"占位
        if args.target_weights is not None:
            target_weights = torch.tensor(args.target_weights).unsqueeze(
                0
            )  # shape(1,tasks)
        else:
            target_weights = torch.ones(targets.shape[1]).unsqueeze(0)
        data_weights = torch.tensor(data_weights_batch).unsqueeze(1)  # shape(batch,1)

        # 只有当损失是bounded_mse(标签形如 "<x / >x" 的不等式)时才需要, 本项目不进入
        if args.loss_function == "bounded_mse":
            lt_target_batch = batch.lt_targets()  # shape(batch, tasks)
            gt_target_batch = batch.gt_targets()  # shape(batch, tasks)
            lt_target_batch = torch.tensor(lt_target_batch)
            gt_target_batch = torch.tensor(gt_target_batch)

        # 【重点】清空上一步累计的梯度 -> 前向。
        # preds 形状为 (batch, 978): 基因-分子配对和对角读出都在 model.forward 内部完成,
        # 这里拿到的已经是"每个基因的预测值"
        # Run model
        model.zero_grad()
        preds = model(
            mol_batch,
            features_batch,
            atom_descriptors_batch,
            atom_features_batch,
            bond_features_batch,
        )

        # Move tensors to correct device
        torch_device = preds.device
        mask = mask.to(torch_device)
        targets = targets.to(torch_device)
        target_weights = target_weights.to(torch_device)
        data_weights = data_weights.to(torch_device)
        if args.loss_function == "bounded_mse":
            lt_target_batch = lt_target_batch.to(torch_device)
            gt_target_batch = gt_target_batch.to(torch_device)

        # 【重点】下面一大串 if/elif 列出 chemprop 支持的全部"损失 x 任务类型"组合;
        # 本项目是 dataset_type=regression + loss_function=mse_dir, 一条都不匹配,
        # 会一路落到最后的 else —— 读的时候这一整段可以直接跳过
        # Calculate losses
        if args.loss_function == "mcc" and args.dataset_type == "classification":
            loss = loss_func(
                preds, targets, data_weights, mask
            ) * target_weights.squeeze(0)
        elif args.loss_function == "mcc":  # multiclass dataset type
            targets = targets.long()
            target_losses = []
            for target_index in range(preds.size(1)):
                target_loss = loss_func(
                    preds[:, target_index, :],
                    targets[:, target_index],
                    data_weights,
                    mask[:, target_index],
                ).unsqueeze(0)
                target_losses.append(target_loss)
            loss = torch.cat(target_losses).to(torch_device) * target_weights.squeeze(0)
        elif args.dataset_type == "multiclass":
            targets = targets.long()
            if args.loss_function == "dirichlet":
                loss = (
                    loss_func(preds, targets, args.evidential_regularization)
                    * target_weights
                    * data_weights
                    * mask
                )
            else:
                target_losses = []
                for target_index in range(preds.size(1)):
                    target_loss = loss_func(
                        preds[:, target_index, :], targets[:, target_index]
                    ).unsqueeze(1)
                    target_losses.append(target_loss)
                loss = (
                    torch.cat(target_losses, dim=1).to(torch_device)
                    * target_weights
                    * data_weights
                    * mask
                )
        elif args.dataset_type == "spectra":
            loss = (
                loss_func(preds, targets, mask) * target_weights * data_weights * mask
            )
        elif args.loss_function == "bounded_mse":
            loss = (
                loss_func(preds, targets, lt_target_batch, gt_target_batch)
                * target_weights
                * data_weights
                * mask
            )
        elif args.loss_function == "evidential":
            loss = (
                loss_func(preds, targets, args.evidential_regularization)
                * target_weights
                * data_weights
                * mask
            )
        elif args.loss_function == "dirichlet":  # classification
            loss = (
                loss_func(preds, targets, args.evidential_regularization)
                * target_weights
                * data_weights
                * mask
            )
        else:
            # 【重点】本项目实际执行的这一行: mse_dir 对每个 (样本, 基因) 逐元素算损失,
            # 得到 (batch, 978); 再乘两个权重(均为 1)和 mask(屏蔽缺失标签)
            loss = loss_func(preds, targets) * target_weights * data_weights * mask
        # 【重点】先乘 mask 求和, 再除以 mask.sum(): 即"只对有效元素取平均",
        # 而不是除以全部元素个数; 所以缺失标签不会稀释 loss 量级
        loss = loss.sum() / mask.sum()

        loss_sum += loss.item()
        iter_count += 1

        # 【重点】标准反向传播三步: 求梯度 -> 可选梯度裁剪(防止梯度爆炸) -> 优化器更新参数
        loss.backward()
        if args.grad_clip:
            nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()

        # NoamLR 是"按 step"更新学习率的调度器, 所以每个 batch 调一次;
        # 其他调度器(如 ExponentialLR)在外层 run_training 里按 epoch 更新
        if isinstance(scheduler, NoamLR):
            scheduler.step()

        n_iter += len(batch)

        # 按频率(默认每 log_frequency 个 batch)打印并写入 tensorboard:
        # loss、参数范数、梯度范数、学习率
        # Log and/or add to tensorboard
        if (n_iter // args.batch_size) % args.log_frequency == 0:
            lrs = scheduler.get_lr()
            pnorm = compute_pnorm(model)
            gnorm = compute_gnorm(model)
            loss_avg = loss_sum / iter_count
            loss_sum = iter_count = 0

            lrs_str = ", ".join(f"lr_{i} = {lr:.4e}" for i, lr in enumerate(lrs))
            debug(
                f"Loss = {loss_avg:.4e}, PNorm = {pnorm:.4f}, GNorm = {gnorm:.4f}, {lrs_str}"
            )

            if writer is not None:
                writer.add_scalar("train_loss", loss_avg, n_iter)
                writer.add_scalar("param_norm", pnorm, n_iter)
                writer.add_scalar("gradient_norm", gnorm, n_iter)
                for i, lr in enumerate(lrs):
                    writer.add_scalar(f"learning_rate_{i}", lr, n_iter)

    return n_iter

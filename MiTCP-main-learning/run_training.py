import json
from logging import Logger
import os
from typing import Dict, List

import numpy as np
import pandas as pd
from tensorboardX import SummaryWriter
import torch
from tqdm import trange
from torch.optim.lr_scheduler import ExponentialLR
import torch.nn as nn

from evaluate import evaluate, evaluate_predictions

# from predict import predict
# 修改:
from chemprop.train.predict import predict

from train import train
from loss_functions import get_loss_func
from chemprop.spectra_utils import normalize_spectra, load_phase_mask
from chemprop.args import TrainArgs
from chemprop.constants import MODEL_FILE_NAME
from chemprop.data import (
    get_class_sizes,
    get_data,
    MoleculeDataLoader,
    MoleculeDataset,
    set_cache_graph,
    split_data,
)
from model import MoleculeModel
from chemprop.nn_utils import param_count, param_count_all
from utils import (
    build_optimizer,
    build_lr_scheduler,
    load_checkpoint,
    makedirs,
    save_checkpoint,
    save_smiles_splits,
    load_frzn_model,
    multitask_mean,
)


# run_training: 单折(或单次)训练的完整流水线, 按以下顺序执行:
#   1) 切分数据 -> 2) 写出 train_full.csv -> 3) 标准化标签(拟合 scaler)
#   -> 4) 建 DataLoader -> 5) 建模型(内部读 train_full.csv 建基因共表达图)
#   -> 6) 逐 epoch 训练/验证/保存最优 -> 7) 用最优模型在测试集预测 -> 8) 落盘分数与预测
def run_training(
    args: TrainArgs, data: MoleculeDataset, logger: Logger = None
) -> Dict[str, List[float]]:
    """
    Loads data, trains a Chemprop model, and returns test scores for the model checkpoint with the highest validation score.

    :param args: A :class:`~chemprop.args.TrainArgs` object containing arguments for
                 loading data and training the Chemprop model.
    :param data: A :class:`~chemprop.data.MoleculeDataset` containing the data.
    :param logger: A logger to record output.
    :return: A dictionary mapping each metric in :code:`args.metrics` to a list of values for each task.

    """
    if logger is not None:
        debug, info = logger.debug, logger.info
    else:
        debug = info = print

    # 固定随机种子, 保证模型权重初始化可复现
    # Set pytorch seed for random initial weights
    torch.manual_seed(args.pytorch_seed)

    # 1) 切分数据: 若指定了 separate_val_path/separate_test_path 就直接读外部文件;
    #    否则按 args.split_type 从整张表里切出 train/val/test(本项目走最后的 else 分支)
    # Split data
    debug(f"Splitting data with seed {args.seed}")
    if args.separate_test_path:
        test_data = get_data(
            path=args.separate_test_path,
            args=args,
            features_path=args.separate_test_features_path,
            atom_descriptors_path=args.separate_test_atom_descriptors_path,
            bond_features_path=args.separate_test_bond_features_path,
            phase_features_path=args.separate_test_phase_features_path,
            smiles_columns=args.smiles_columns,
            loss_function=args.loss_function,
            logger=logger,
        )
    if args.separate_val_path:
        val_data = get_data(
            path=args.separate_val_path,
            args=args,
            features_path=args.separate_val_features_path,
            atom_descriptors_path=args.separate_val_atom_descriptors_path,
            bond_features_path=args.separate_val_bond_features_path,
            phase_features_path=args.separate_val_phase_features_path,
            smiles_columns=args.smiles_columns,
            loss_function=args.loss_function,
            logger=logger,
        )

    if args.separate_val_path and args.separate_test_path:
        train_data = data
    elif args.separate_val_path:
        train_data, _, test_data = split_data(
            data=data,
            split_type=args.split_type,
            sizes=args.split_sizes,
            key_molecule_index=args.split_key_molecule,
            seed=args.seed,
            num_folds=args.num_folds,
            args=args,
            logger=logger,
        )
    elif args.separate_test_path:
        train_data, val_data, _ = split_data(
            data=data,
            split_type=args.split_type,
            sizes=args.split_sizes,
            key_molecule_index=args.split_key_molecule,
            seed=args.seed,
            num_folds=args.num_folds,
            args=args,
            logger=logger,
        )
    else:  # 实际
        train_data, val_data, test_data = split_data(
            data=data,
            split_type=args.split_type,
            sizes=args.split_sizes,
            key_molecule_index=args.split_key_molecule,
            seed=args.seed,
            num_folds=args.num_folds,
            args=args,
            logger=logger,
        )

    if args.dataset_type == "classification":
        class_sizes = get_class_sizes(data)
        debug("Class sizes")
        for i, task_class_sizes in enumerate(class_sizes):
            debug(
                f"{args.task_names[i]} "
                f'{", ".join(f"{cls}: {size * 100:.2f}%" for cls, size in enumerate(task_class_sizes))}'
            )
        train_class_sizes = get_class_sizes(train_data, proportion=False)
        args.train_class_sizes = train_class_sizes

    # 2) 【关键】把本折切分结果写成 train_full.csv / val_full.csv / test_full.csv 等;
    #    后面的模型构造会读 train_full.csv 来构建基因共表达图(见 model.py 的 extra_data_readin)
    if args.save_smiles_splits:
        save_smiles_splits(
            data_path=args.data_path,
            save_dir=args.save_dir,
            task_names=args.task_names,
            features_path=args.features_path,
            train_data=train_data,
            val_data=val_data,
            test_data=test_data,
            smiles_columns=args.smiles_columns,
            logger=logger,
        )

    # 可选: 对额外特征/原子描述符/键特征做标准化(仅当启用对应参数); 本项目只用 SMILES, 不会进入
    if args.features_scaling:
        features_scaler = train_data.normalize_features(replace_nan_token=0)
        val_data.normalize_features(features_scaler)
        test_data.normalize_features(features_scaler)
    else:
        features_scaler = None

    if args.atom_descriptor_scaling and args.atom_descriptors is not None:
        atom_descriptor_scaler = train_data.normalize_features(
            replace_nan_token=0, scale_atom_descriptors=True
        )
        val_data.normalize_features(atom_descriptor_scaler, scale_atom_descriptors=True)
        test_data.normalize_features(
            atom_descriptor_scaler, scale_atom_descriptors=True
        )
    else:
        atom_descriptor_scaler = None

    if args.bond_feature_scaling and args.bond_features_size > 0:
        bond_feature_scaler = train_data.normalize_features(
            replace_nan_token=0, scale_bond_features=True
        )
        val_data.normalize_features(bond_feature_scaler, scale_bond_features=True)
        test_data.normalize_features(bond_feature_scaler, scale_bond_features=True)
    else:
        bond_feature_scaler = None

    args.train_data_size = len(train_data)

    debug(
        f"Total size = {len(data):,} | "
        f"train size = {len(train_data):,} | val size = {len(val_data):,} | test size = {len(test_data):,}"
    )

    # 验证集必须有: chemprop 靠它在训练中选最优 checkpoint; 测试集为空只跳过最终评估
    if len(val_data) == 0:
        raise ValueError(
            "The validation data split is empty. During normal chemprop training (non-sklearn functions), \
            a validation set is required to conduct early stopping according to the selected evaluation metric. This \
            may have occurred because validation data provided with `--separate_val_path` was empty or contained only invalid molecules."
        )

    if len(test_data) == 0:
        debug(
            "The test data split is empty. This may be either because splitting with no test set was selected, \
            such as with `cv-no-test`, or because test data provided with `--separate_test_path` was empty or contained only invalid molecules. \
            Performance on the test set will not be evaluated and metric scores will return `nan` for each task."
        )
        empty_test_set = True
    else:
        empty_test_set = False

    # 3) 【关键】回归任务: 只用训练集拟合 scaler(每个基因一个均值/标准差), 把训练标签标准化为 (y-mean)/std;
    #    val/test 的 target 保持原始值; 评估时 predict 用 scaler 把预测值 inverse_transform 回原始量纲再算指标
    # Initialize scaler and scale training targets by subtracting mean and dividing standard deviation (regression only)

    # CTP 是 978 个基因的变化量，各列量纲差得离谱：有的基因波动 ±0.01，有的能到 ±5。
    # 直接算 MSE，loss 几乎全被少数几个大尺度基因主导，小尺度基因的梯度被淹没，训练不均衡、学习率也难调。
    if args.dataset_type == "regression":
        debug("Fitting scaler")
        # ？那里有把target标准化？
        # A: 有, 但只标准化 train。normalize_targets() = 取 raw_targets -> 按基因(列)算 mean/std
        #    -> (y-mean)/std 写回 targets, 返回的 scaler 会随 checkpoint 保存, 推理时 inverse_transform 用。
        #    原因: 978 个基因量纲差几个数量级, 不标准化时 MSE/梯度会被少数大尺度基因主导。
        #    位置: 必须在切分之后(统计量只能来自 train), 又在 DataLoader/训练之前(batch 取到的已是 z-score);
        #    train_full.csv 在 151 行已落盘, 所以 CSV 存的是标准化前的原始值。
        #    注意: val/test 的 target 没有被标准化(上面旧注释已更正); 实际是评估时 predict(scaler=scaler)
        #    把预测值还原回原始量纲, 再和原始 target 算 RMSE。所以训练 batch 里的 target 是 z-score,
        #    验证集的 val RMSE 是原始量纲, 两个不能直接对比。
        #    缺失标签标准化后仍是 None(transform 用 replace_nan_token=None), 不影响 mask。
        scaler = train_data.normalize_targets()
        args.spectra_phase_mask = None

    elif args.dataset_type == "spectra":
        debug("Normalizing spectra and excluding spectra regions based on phase")
        args.spectra_phase_mask = load_phase_mask(args.spectra_phase_mask_path)
        for dataset in [train_data, test_data, val_data]:
            data_targets = normalize_spectra(
                spectra=dataset.targets(),
                phase_features=dataset.phase_features(),
                phase_mask=args.spectra_phase_mask,
                excluded_sub_value=None,
                threshold=args.spectra_target_floor,
            )
            dataset.set_targets(data_targets)
        scaler = None
    else:
        args.spectra_phase_mask = None
        scaler = None

    # 4) 按 args.loss_function 取损失函数(本项目为 mse_dir: MSE + 方向惩罚)
    # Q:为什么要用这个损失呢？
    # Get loss function
    loss_func = get_loss_func(args)

    # 5) 先取好测试集的 SMILES/标签; sum_test_preds 用来累加 ensemble 中各模型的预测
    # Set up test set evaluation

    # ？.smiles()是什么方法？
    # A: test_data 是 chemprop.data.MoleculeDataset(torch Dataset 子类), 内部 self._data 是 MoleculeDatapoint 列表;
    #    由 split_data 的 MoleculeDataset(test) 构造, 源头是 get_data 读的 ctp_phase1+2.csv。
    #    .smiles() = [d.smiles for d in _data], 返回 List[List[str]], 如 [['CCO'], ...];
    #    内层是列表是因为 chemprop 支持一个样本多个分子(反应物/溶剂), 本项目内层长度 1; flatten=True 可拍平。
    #    .targets() = [d.targets for d in _data], 形状 (1044, 978), 元素为 float 或 None;
    #    此时只标准化了 train, 所以这里是原始 CTP。
    #    这两个是内存访问器, 不是文件; fold_0/test_smiles.csv / test_full.csv 是 save_smiles_splits
    #    另写的副本, 与本行没有读取关系。
    #    用途: len(test_smiles) 分配 sum_test_preds; test_targets 送 evaluate_predictions 算 RMSE;
    #    test_smiles 最后写进 test_preds.csv。
    test_smiles, test_targets = test_data.smiles(), test_data.targets()

    if args.dataset_type == "multiclass":
        sum_test_preds = np.zeros(
            (len(test_smiles), args.num_tasks, args.multiclass_num_classes)
        )
    else:
        sum_test_preds = np.zeros((len(test_smiles), args.num_tasks))

    # 数据量小: 开启图特征缓存且用单进程(规避 Windows spawn 重跑顶层脚本); 数据量大则不缓存、多进程并行
    # Automatically determine whether to cache
    if len(data) <= args.cache_cutoff:
        set_cache_graph(True)
        num_workers = 0
    else:
        set_cache_graph(False)
        num_workers = args.num_workers

    # 6) 三个 DataLoader: 训练集打乱(shuffle), 验证/测试集不打乱(保证预测与标签顺序一致)
    # Create data loaders
    train_data_loader = MoleculeDataLoader(
        dataset=train_data,
        batch_size=args.batch_size,
        num_workers=num_workers,
        class_balance=args.class_balance,
        shuffle=True,
        seed=args.seed,
    )
    val_data_loader = MoleculeDataLoader(
        dataset=val_data, batch_size=args.batch_size, num_workers=num_workers
    )
    test_data_loader = MoleculeDataLoader(
        dataset=test_data, batch_size=args.batch_size, num_workers=num_workers
    )

    if args.class_balance:
        debug(
            f"With class_balance, effective train size = {train_data_loader.iter_size:,}"
        )

    # 7) 训练 ensemble_size 个模型(各自独立初始化), 最后对测试预测取平均
    # Train ensemble of models
    for model_idx in range(args.ensemble_size):
        # Tensorboard writer
        save_dir = os.path.join(args.save_dir, f"model_{model_idx}")
        makedirs(save_dir)
        try:
            writer = SummaryWriter(log_dir=save_dir)
        except:
            writer = SummaryWriter(logdir=save_dir)

        # 8) 【关键】构造模型: MoleculeModel.__init__ 会读 save_dir/train_full.csv,
        #    按 978 个基因的 Pearson 相关(|r|>0.4 连边)构建共表达图, 这是 MiTCP 与普通 chemprop 的核心差异
        # Load/build model
        if args.checkpoint_paths is not None:
            debug(f"Loading model {model_idx} from {args.checkpoint_paths[model_idx]}")
            model = load_checkpoint(args.checkpoint_paths[model_idx], logger=logger)
        else:
            debug(f"Building model {model_idx}")
            model = MoleculeModel(args)

        # Optionally, overwrite weights:
        if args.checkpoint_frzn is not None:
            debug(f"Loading and freezing parameters from {args.checkpoint_frzn}.")
            model = load_frzn_model(
                model=model, path=args.checkpoint_frzn, current_args=args, logger=logger
            )

        debug(model)

        if args.checkpoint_frzn is not None:
            debug(f"Number of unfrozen parameters = {param_count(model):,}")
            debug(f"Total number of parameters = {param_count_all(model):,}")
        else:
            debug(f"Number of parameters = {param_count_all(model):,}")

        if args.cuda:
            debug("Moving model to cuda")
        model = model.to(args.device)

        # 先存一次 checkpoint: 即使 epochs=0, 后续加载/评估也能找到模型文件
        # Ensure that model is saved in correct location for evaluation if 0 epochs
        save_checkpoint(
            os.path.join(save_dir, MODEL_FILE_NAME),
            model,
            scaler,
            features_scaler,
            atom_descriptor_scaler,
            bond_feature_scaler,
            args,
        )

        # 9) 优化器(chemprop 默认 Adam) + 学习率调度器(chemprop 默认 NoamLR)
        # Optimizers
        optimizer = build_optimizer(model, args)

        # Learning rate schedulers
        scheduler = build_lr_scheduler(optimizer, args)

        # 10)
        # 重点看一下
        # 【核心循环】每个 epoch: train() 更新权重 -> evaluate() 在验证集算指标 -> 指标变好则保存 checkpoint
        #     best_score 初始为 ±inf, 记录当前最优验证分数与对应 epoch
        # Run training
        best_score = float("inf") if args.minimize_score else -float("inf")
        best_epoch, n_iter = 0, 0
        for epoch in trange(args.epochs):
            debug(f"Epoch {epoch}")
            n_iter = train(
                model=model,
                data_loader=train_data_loader,
                loss_func=loss_func,
                optimizer=optimizer,
                scheduler=scheduler,
                args=args,
                n_iter=n_iter,
                logger=logger,
                writer=writer,
            )
            if isinstance(scheduler, ExponentialLR):
                scheduler.step()
            val_scores = evaluate(
                model=model,
                data_loader=val_data_loader,
                num_tasks=args.num_tasks,
                metrics=args.metrics,
                dataset_type=args.dataset_type,
                scaler=scaler,
                logger=logger,
            )

            for metric, scores in val_scores.items():
                # Average validation score\
                mean_val_score = multitask_mean(scores, metric=metric)
                debug(f"Validation {metric} = {mean_val_score:.6f}")
                writer.add_scalar(f"validation_{metric}", mean_val_score, n_iter)

                if args.show_individual_scores:
                    # Individual validation scores
                    for task_name, val_score in zip(args.task_names, scores):
                        debug(f"Validation {task_name} {metric} = {val_score:.6f}")
                        writer.add_scalar(
                            f"validation_{task_name}_{metric}", val_score, n_iter
                        )

            # 验证指标变好(minimize_score 时更小, 否则更大)就保存 checkpoint
            # Save model checkpoint if improved validation score
            mean_val_score = multitask_mean(val_scores[args.metric], metric=args.metric)
            if (
                args.minimize_score
                and mean_val_score < best_score
                or not args.minimize_score
                and mean_val_score > best_score
            ):
                best_score, best_epoch = mean_val_score, epoch
                save_checkpoint(
                    os.path.join(save_dir, MODEL_FILE_NAME),
                    model,
                    scaler,
                    features_scaler,
                    atom_descriptor_scaler,
                    bond_feature_scaler,
                    args,
                )

        # 11) 训练结束: 载回"验证最优"的模型(不是最后一个 epoch), 在测试集上预测并算指标
        # Evaluate on test set using model with best validation score
        info(
            f"Model {model_idx} best validation {args.metric} = {best_score:.6f} on epoch {best_epoch}"
        )
        model = load_checkpoint(
            os.path.join(save_dir, MODEL_FILE_NAME), device=args.device, logger=logger
        )

        if empty_test_set:
            info(
                f"Model {model_idx} provided with no test set, no metric evaluation will be performed."
            )
        else:
            test_preds = predict(
                model=model, data_loader=test_data_loader, scaler=scaler
            )
            test_scores = evaluate_predictions(
                preds=test_preds,
                targets=test_targets,
                num_tasks=args.num_tasks,
                metrics=args.metrics,
                dataset_type=args.dataset_type,
                gt_targets=test_data.gt_targets(),
                lt_targets=test_data.lt_targets(),
                logger=logger,
            )

            if len(test_preds) != 0:
                sum_test_preds += np.array(test_preds)

            # Average test score
            for metric, scores in test_scores.items():
                avg_test_score = np.nanmean(scores)
                info(f"Model {model_idx} test {metric} = {avg_test_score:.6f}")
                writer.add_scalar(f"test_{metric}", avg_test_score, 0)

                if args.show_individual_scores and args.dataset_type != "spectra":
                    # Individual test scores
                    for task_name, test_score in zip(args.task_names, scores):
                        info(
                            f"Model {model_idx} test {task_name} {metric} = {test_score:.6f}"
                        )
                        writer.add_scalar(
                            f"test_{task_name}_{metric}", test_score, n_iter
                        )
        writer.close()

    # 12) ensemble 评估: 先把各模型的测试预测求平均, 再用平均预测算最终指标
    # Evaluate ensemble on test set
    if empty_test_set:
        ensemble_scores = {
            metric: [np.nan for task in args.task_names] for metric in args.metrics
        }
    else:
        avg_test_preds = (sum_test_preds / args.ensemble_size).tolist()

        ensemble_scores = evaluate_predictions(
            preds=avg_test_preds,
            targets=test_targets,
            num_tasks=args.num_tasks,
            metrics=args.metrics,
            dataset_type=args.dataset_type,
            gt_targets=test_data.gt_targets(),
            lt_targets=test_data.lt_targets(),
            logger=logger,
        )

    for metric, scores in ensemble_scores.items():
        # Average ensemble score
        mean_ensemble_test_score = multitask_mean(scores, metric=metric)
        info(f"Ensemble test {metric} = {mean_ensemble_test_score:.6f}")

        # Individual ensemble scores
        if args.show_individual_scores:
            for task_name, ensemble_score in zip(args.task_names, scores):
                info(f"Ensemble test {task_name} {metric} = {ensemble_score:.6f}")

    # 13) 落盘: 最终指标存 test_scores.json; 若 save_preds 则把 ensemble 平均预测写成 test_preds.csv
    # Save scores
    with open(os.path.join(args.save_dir, "test_scores.json"), "w") as f:
        json.dump(ensemble_scores, f, indent=4, sort_keys=True)

    # Optionally save test preds
    if args.save_preds and not empty_test_set:
        test_preds_dataframe = pd.DataFrame(data={"smiles": test_data.smiles()})

        for i, task_name in enumerate(args.task_names):
            test_preds_dataframe[task_name] = [pred[i] for pred in avg_test_preds]

        test_preds_dataframe.to_csv(
            os.path.join(args.save_dir, "test_preds.csv"), index=False
        )

    return ensemble_scores

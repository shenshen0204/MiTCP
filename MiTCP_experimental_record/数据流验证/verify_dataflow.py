# -*- coding: utf-8 -*-
"""MiTCP 版本 0 数据流验证：ctp_phase1+2.csv -> MoleculeDataset -> loss。

与《数据流图.md》的 ①~⑧ 一一对应，每一步都做形状/数值断言：
    ① get_data            CSV -> MoleculeDataset（smiles + 978 targets + mask）
    ② split_data          8351 / 1044 / 1044（全量模式）
    ③ save_smiles_splits  落盘 train/val/test_full.csv（写到本目录 checkpoints/）
    ④ normalize_targets   只标准化 train targets，得到 scaler
    ⑤ DataLoader+collate  8 个分子 -> 8 个 MolGraph -> 1 个 BatchMolGraph
    ⑥ model.forward       [8, 978]，并手工复算后半段核对
    ⑦ MSE_dir loss        z-score 空间、mask 归一化
    ⑧ scaler 反变换        回到原始量纲

只做 1 次前向 + 1 次 loss，CPU 运行，不训练；产物写到本目录 checkpoints/
（被仓库 .gitignore 的 **/checkpoints/ 覆盖），不碰 MiTCP-main-learning/checkpoints/。

用法：
    E:/pydev/envs/MiTCP/python.exe ".../verify_dataflow.py"
    E:/pydev/envs/MiTCP/python.exe ".../verify_dataflow.py" --quick   # 前 512 行，快速自检
"""

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]                     # .../MiTCP
PROJECT = REPO_ROOT / "MiTCP-main-learning"     # 版本 0
DATA_CSV = PROJECT / "ctp_phase1+2.csv"
ARTIFACTS = HERE / "checkpoints"                # 被 .gitignore 覆盖，独立于项目 checkpoint
sys.path.insert(0, str(PROJECT))

from chemprop.args import TrainArgs
from chemprop.data import (
    get_data,
    get_task_names,
    MoleculeDataset,
    MoleculeDataLoader,
    split_data,
)
from chemprop.features import BatchMolGraph, MolGraph, get_atom_fdim, get_bond_fdim

from model import MoleculeModel
from loss_functions import get_loss_func
from utils import save_smiles_splits

QUICK_ROWS = 512
CHECKS = []


def check(name, cond, detail=""):
    ok = bool(cond)
    CHECKS.append((name, ok))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))
    return ok


def banner(step, text):
    print(f"\n{'=' * 12} {step} {text} {'=' * 12}")


def targets_to_array(dataset):
    """targets() -> float 矩阵，None 变 NaN（便于整体统计）。"""
    rows = []
    for tb in dataset.targets():
        rows.append([np.nan if x is None else float(x) for x in tb])
    return np.asarray(rows, dtype=np.float64)


def build_args(save_dir):
    argv = [
        "--data_path", str(DATA_CSV),
        "--dataset_type", "regression",
        "--save_dir", str(save_dir),
        "--batch_size", "8",
        "--num_workers", "0",
        "--seed", "0",
        "--pytorch_seed", "0",
        "--epochs", "1",
        "--split_sizes", "0.8", "0.1", "0.1",
        "--hidden_size", "300",
        "--depth", "3",
        "--dropout", "0.2",
        "--no_cuda",   # 只验证形状/数值，CPU 即可，避免占显存
    ]
    args = TrainArgs().parse_args(argv)
    # 与 train_MiTCP.py 中 parse 之后手动设置的项保持一致
    args.loss_function = "mse_dir"
    args.ffn_hidden_size = 512
    args.ffn_num_layers = 4
    return args


def pick_clean_sample(dataset, uniq_raw):
    """挑一个 (在 CSV 中 SMILES 唯一 且 978 个标签都非 None) 的样本。"""
    for i, sm in enumerate(dataset.smiles()):
        if sm[0] in uniq_raw.index and all(x is not None for x in dataset.targets()[i]):
            return i, sm[0]
    return None, None


def main():
    t0 = time.time()
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="只取前 512 行，比例不变")
    cli = parser.parse_args()
    quick = cli.quick

    assert DATA_CSV.exists(), f"找不到数据文件: {DATA_CSV}"
    print("=" * 70)
    print("MiTCP 版本0 数据流验证：csv -> MoleculeDataset -> BatchMolGraph -> loss")
    print(f"数据 : {DATA_CSV}")
    print(f"产物 : {ARTIFACTS}  (git 已忽略)")
    print(f"模式 : {'quick(前 %d 行)' % QUICK_ROWS if quick else 'full(全量)'}")
    print("=" * 70)

    # ---------------------------------------------------------------- 0. 参数
    args = build_args(ARTIFACTS)
    args.task_names = get_task_names(
        path=str(DATA_CSV),
        smiles_columns=args.smiles_columns,
        target_columns=args.target_columns,
        ignore_columns=args.ignore_columns,
    )
    check("args.task_names 共 978 个基因", len(args.task_names) == 978, f"len={len(args.task_names)}")
    check("args.num_tasks == 978（决定模型 output_size）", args.num_tasks == 978, f"{args.num_tasks}")

    # ------------------------------------------- ① CSV -> MoleculeDataset
    banner("①", "CSV -> MoleculeDataset")
    raw = pd.read_csv(DATA_CSV, nrows=(QUICK_ROWS if quick else None))
    check("CSV 列数 = 979（1 smiles + 978 基因）", raw.shape[1] == 979, f"shape={raw.shape}")
    check("首列是 smiles", str(raw.columns[0]) == "smiles", str(raw.columns[0]))

    data = get_data(
        path=str(DATA_CSV),
        args=args,
        skip_none_targets=True,
        data_weights_path=None,
        logger=None,
        max_data_size=(QUICK_ROWS if quick else None),
    )
    args.features_size = data.features_size()
    check("MoleculeDataset 条数 = CSV 行数", len(data) == len(raw), f"{len(data)} vs {len(raw)}")
    if not quick:
        check("全量数据 = 10439 条", len(data) == 10439, f"{len(data)}")
    d0 = data[0]
    check("datapoint.smiles 是长度 1 的列表", isinstance(d0.smiles, list) and len(d0.smiles) == 1, f"{d0.smiles}")
    check("datapoint.targets 长度 = 978", len(d0.targets) == 978, f"{len(d0.targets)}")
    n_none = sum(x is None for tb in data.targets() for x in tb)
    check("缺失标签个数 = 0", n_none == 0, f"None 数={n_none}")

    # ---------------------------------------------------- ② split_data
    banner("②", "split_data：0.8 / 0.1 / 0.1")
    train_data, val_data, test_data = split_data(
        data=data,
        split_type=args.split_type,
        sizes=args.split_sizes,
        key_molecule_index=args.split_key_molecule,
        seed=args.seed,
        num_folds=args.num_folds,
        args=args,
        logger=None,
    )
    n = len(data)
    exp_train = int(args.split_sizes[0] * n)
    exp_trainval = int((args.split_sizes[0] + args.split_sizes[1]) * n)
    expect = (exp_train, exp_trainval - exp_train, n - exp_trainval)
    got = (len(train_data), len(val_data), len(test_data))
    check("切分大小 = 比例向下取整", got == expect, f"got={got}, expect={expect}")
    if not quick:
        check("全量切分 = 8351 / 1044 / 1044", got == (8351, 1044, 1044), f"{got}")
    dup_rows = int(raw["smiles"].duplicated(keep=False).sum())
    print(f"[info] CSV 中重复 SMILES 的行数: {dup_rows}")

    # ---------------------------------------- ③ save_smiles_splits
    banner("③", "save_smiles_splits：落盘 train/val/test_full.csv")
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    save_smiles_splits(
        data_path=str(DATA_CSV),
        save_dir=str(ARTIFACTS),
        task_names=args.task_names,
        train_data=train_data,
        val_data=val_data,
        test_data=test_data,
        smiles_columns=args.smiles_columns,
    )
    train_full = ARTIFACTS / "train_full.csv"
    check("train_full.csv 已生成", train_full.exists(), str(train_full))
    # 用 csv.reader 数记录：chemprop 在 Windows 上会写出 \r\r\n，按物理行数会翻倍
    with open(train_full, encoding="utf-8", newline="") as f:
        n_rows = sum(1 for row in csv.reader(f) if row) - 1
    check("train_full.csv 数据行数 = len(train)", n_rows == len(train_data), f"{n_rows} vs {len(train_data)}")
    check("split_indices.pckl 已生成", (ARTIFACTS / "split_indices.pckl").exists())
    print(f"[info] 模型将读取 {train_full} 构建共表达图（Pearson |r|>0.4）")

    # ------------------------------------------ ④ normalize_targets
    banner("④", "normalize_targets：只标准化 train")
    scaler = train_data.normalize_targets()
    means = np.asarray(scaler.means, dtype=np.float64)
    stds = np.asarray(scaler.stds, dtype=np.float64)
    check("scaler means / stds 各 978 维", means.shape == (978,) and stds.shape == (978,), f"{means.shape}, {stds.shape}")
    check("scaler stds 均为正", np.all(stds > 0), f"min={stds.min():.4g}")

    Z = targets_to_array(train_data)
    col_mean = np.nanmean(Z, axis=0)
    col_std = np.nanstd(Z, axis=0)
    check("train targets 按列均值 ≈ 0", np.nanmax(np.abs(col_mean)) < 1e-5,
          f"max|mean|={np.nanmax(np.abs(col_mean)):.2e}")
    check("train targets 按列标准差 ≈ 1", np.nanmax(np.abs(col_std - 1)) < 1e-4,
          f"max|std-1|={np.nanmax(np.abs(col_std - 1)):.2e}")

    # 用一个唯一 SMILES 的样本核对 (raw-μ)/σ
    uniq_raw = raw[~raw["smiles"].duplicated(keep=False)].set_index("smiles")
    i_tr, s_tr = pick_clean_sample(train_data, uniq_raw)
    if s_tr is not None and s_tr in uniq_raw.index:
        y = uniq_raw.loc[s_tr, args.task_names].to_numpy(dtype=np.float64)
        z_expected = (y - means) / stds
        z_got = np.asarray(train_data.targets()[i_tr], dtype=np.float64)
        check("train 样本 target = (raw - mean) / std", np.allclose(z_expected, z_got, atol=1e-5),
              f"max diff={np.max(np.abs(z_expected - z_got)):.2e}")
        # inverse_transform 内部用 np.where(..., None, ...) 会返回 object 数组，这里显式转 float
        back = np.asarray(scaler.inverse_transform(z_got.reshape(1, -1))[0], dtype=np.float64)
        check("scaler 反变换可还原原始值", np.allclose(back, y, atol=1e-5),
              f"max diff={np.max(np.abs(back - y)):.2e}")
    else:
        print("[info] 未找到唯一 SMILES 的 train 样本，跳过逐列对照")

    i_va, s_va = pick_clean_sample(val_data, uniq_raw)
    if s_va is not None:
        y_va = uniq_raw.loc[s_va, args.task_names].to_numpy(dtype=np.float64)
        got_va = np.asarray(val_data.targets()[i_va], dtype=np.float64)
        check("val target 仍是原始值（未被标准化）", np.allclose(y_va, got_va, atol=1e-6),
              f"max diff={np.max(np.abs(y_va - got_va)):.2e}")
    else:
        print("[info] 未找到唯一 SMILES 的 val 样本，跳过")

    # --------------------------------- ⑤ DataLoader -> MolGraph -> BatchMolGraph
    banner("⑤", "DataLoader + collate：B 个 MolGraph -> 1 个 BatchMolGraph")
    subset = MoleculeDataset(train_data[:8])
    loader = MoleculeDataLoader(dataset=subset, batch_size=8, num_workers=0)
    batch = next(iter(loader))
    mol_batch = batch.batch_graph()
    check("forward 的 batch 是 list", isinstance(mol_batch, list), type(mol_batch).__name__)
    check("len(batch) == 1（分子种类数，不是 B）", len(mol_batch) == 1, f"{len(mol_batch)}")
    bmg = mol_batch[0]
    check("batch[0] 是 BatchMolGraph", isinstance(bmg, BatchMolGraph), type(bmg).__name__)
    check("BatchMolGraph 内含 8 个分子（a_scope 长度）", len(bmg.a_scope) == 8,
          f"a_scope[:3]={bmg.a_scope[:3]}")

    f_atoms, f_bonds, a2b, b2a, b2revb, a_scope, b_scope = bmg.get_components(atom_messages=False)
    check("f_atoms 形状 = (N_atoms, 133)", f_atoms.dim() == 2 and f_atoms.shape[1] == get_atom_fdim(),
          f"{tuple(f_atoms.shape)}")
    check("f_bonds 形状 = (E, 147)", f_bonds.dim() == 2 and f_bonds.shape[1] == get_bond_fdim(atom_messages=False),
          f"{tuple(f_bonds.shape)}")
    check("a_scope 原子数之和 = f_atoms 行数 - 1（padding 原子 0）",
          sum(a for _, a in a_scope) == f_atoms.shape[0] - 1,
          f"sum={sum(a for _, a in a_scope)}, N={f_atoms.shape[0]}")

    # 显式展示 collate 前的中间态：List[MolGraph]
    mol_graphs = [MolGraph(s) for s in subset.smiles(flatten=True)]
    rebuilt = BatchMolGraph(mol_graphs)
    check("collate 前确有 8 个 MolGraph", len(mol_graphs) == 8, f"{len(mol_graphs)}")
    check("8 个 MolGraph 重建的 BatchMolGraph 与 DataLoader 一致",
          rebuilt.a_scope == bmg.a_scope and torch.equal(rebuilt.f_atoms, bmg.f_atoms), "")

    tb = batch.targets()
    mb = batch.mask()
    check("batch targets 形状 = (8, 978)", np.asarray(tb).shape == (8, 978), f"{np.asarray(tb).shape}")

    # ------------------------------------------ ⑥ model.forward
    banner("⑥", "MoleculeModel.forward：[8, 978]")
    torch.manual_seed(args.pytorch_seed)
    model = MoleculeModel(args).to(args.device)
    model.eval()
    check("共表达图 edge_index 形状首维 = 2", tuple(model.edge_index.shape)[0] == 2,
          f"{tuple(model.edge_index.shape)}")
    e = model.edge_index.shape[1]
    print(f"[info] 共表达图边数 E={e}，占 978*977/2 的比例 {e / (978 * 977 / 2):.2%}")
    check("edge_index 只存上三角（i<j）", bool((model.edge_index[0] < model.edge_index[1]).all()), "")

    with torch.no_grad():
        enc = model.encoder(mol_batch, None, None, None, None)
        preds = model(mol_batch, None, None, None, None)
    check("MPN 输出 [8, 300]", tuple(enc.shape) == (8, 300), f"{tuple(enc.shape)}")
    check("forward 输出 [8, 978]", tuple(preds.shape) == (8, 978), f"{tuple(preds.shape)}")
    check("预测值全部有限", bool(torch.isfinite(preds).all()), "")

    # 手工复算 forward 后半段：gene embedding + GCN + 配对 + FFN + 对角
    with torch.no_grad():
        gene = model.gene_embedding_layer(model.gene_ctp_ids)
        gene = model.GCN1(gene, edge_index=model.edge_index)
        gene = model.GCN2(gene, edge_index=model.edge_index)
        B, G = enc.shape[0], gene.shape[0]
        gm = torch.cat([gene.unsqueeze(0).repeat(B, 1, 1), enc.unsqueeze(1).repeat(1, G, 1)], dim=2)
        check("拼接后 gene_mol 形状 = [8, 978, 600]", tuple(gm.shape) == (8, 978, 600), f"{tuple(gm.shape)}")
        gm = torch.relu(model.ffn1(gm))
        gm = torch.relu(model.ffn2(gm))
        gm = torch.relu(model.ffn3(gm))
        gm = model.ffn4(gm)
        check("ffn4 输出 = [8, 978, 978]", tuple(gm.shape) == (8, 978, 978), f"{tuple(gm.shape)}")
        manual = torch.diagonal(gm, dim1=-2, dim2=-1)
    check("手工复算与 model.forward 输出一致", torch.allclose(manual, preds, atol=1e-5),
          f"max diff={(manual - preds).abs().max().item():.2e}")

    # ------------------------------------------------ ⑦ MSE_dir loss
    banner("⑦", "MSE_dir loss（z-score 空间，mask 归一化）")
    targets_t = torch.tensor(
        [[0 if x is None else x for x in row] for row in tb],
        dtype=torch.float32, device=args.device,
    )
    mask_t = torch.tensor(mb, dtype=torch.bool, device=args.device)
    loss_func = get_loss_func(args)
    elem = loss_func(preds, targets_t)
    loss = (elem * mask_t).sum() / mask_t.sum()
    mse = (((preds - targets_t) ** 2) * mask_t).sum() / mask_t.sum()
    check("loss 逐元素矩阵形状 = (8, 978)", tuple(elem.shape) == (8, 978), f"{tuple(elem.shape)}")
    check("loss 是有限标量", bool(torch.isfinite(loss)), f"loss={loss.item():.6f}")
    check("mse_dir >= 纯 MSE（方向项非负）", bool(loss >= mse - 1e-6),
          f"loss={loss.item():.6f}, mse={mse.item():.6f}")

    # ------------------------------------------------- ⑧ 反变换
    banner("⑧", "scaler.inverse_transform：回原始量纲")
    inv = np.asarray(scaler.inverse_transform(preds.detach().cpu().numpy()), dtype=np.float64)
    check("反变换输出形状 = (8, 978)", inv.shape == (8, 978), f"{inv.shape}")
    print(f"[info] 预测原始量纲: mean={inv.mean():.4f}, std={inv.std():.4f}")

    # ------------------------------------------------------ 汇总
    n_pass = sum(ok for _, ok in CHECKS)
    n_fail = len(CHECKS) - n_pass
    print("\n" + "=" * 70)
    print(f"结果: {n_pass} PASS / {n_fail} FAIL，用时 {time.time() - t0:.1f}s")
    print(f"产物目录: {ARTIFACTS}")
    print("=" * 70)
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())

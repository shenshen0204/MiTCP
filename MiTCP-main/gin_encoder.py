"""版本1：GIN 风格分子编码器，用于替换 chemprop 的 MPN（D-MPNN）。

接口与 chemprop.models.mpn.MPN 完全一致：
    输入  batch = List[BatchMolGraph]（或 List[List[SMILES]]）
    输出  [num_molecules, hidden_size]
因此 model.py 只需替换一行，训练/预测/评估流程无需改动。

与 MPN 的机制差异：
    MPN (D-MPNN)：消息挂在有向键上，每步减去反向键消息（防原路回弹）
    GIN (本实现) ：消息挂在原子上，邻居（入边）消息求和后过 MLP，
                   采用 GIN 的 (1+eps)*x + Σh_u 更新式，sum 聚合
"""

from typing import List

import numpy as np
import torch
import torch.nn as nn

from chemprop.features import BatchMolGraph, get_atom_fdim, get_bond_fdim, mol2graph
from chemprop.nn_utils import get_activation_function


class GINMolEncoder(nn.Module):

    def __init__(self, args):
        super().__init__()
        # 与 MPN 相同的方式取特征维度：f_atoms 133 维，f_bonds 147 维（键特征 + 一端原子特征）
        self.atom_fdim = get_atom_fdim(
            overwrite_default_atom=args.overwrite_default_atom_features,
            is_reaction=(args.reaction or args.reaction_solvent),
        )
        self.bond_fdim = get_bond_fdim(
            overwrite_default_atom=args.overwrite_default_atom_features,
            overwrite_default_bond=args.overwrite_default_bond_features,
            atom_messages=False,
            is_reaction=(args.reaction or args.reaction_solvent),
        )
        self.hidden_size = args.hidden_size
        self.device = args.device
        self.aggregation = args.aggregation
        self.aggregation_norm = args.aggregation_norm
        self.use_input_features = args.use_input_features

        self.atom_proj = nn.Linear(self.atom_fdim, self.hidden_size)
        self.edge_proj = nn.Linear(self.bond_fdim, self.hidden_size)

        act = get_activation_function(args.activation)
        self.mlps = nn.ModuleList(
            nn.Sequential(
                nn.Linear(self.hidden_size, self.hidden_size),
                act,
                nn.Linear(self.hidden_size, self.hidden_size),
            )
            for _ in range(args.depth)
        )
        # GIN 的 eps：每层一个可学习标量；1 维参数不会被 initialize_weights 重置
        self.eps = nn.Parameter(torch.zeros(args.depth))

        self.out = nn.Linear(self.hidden_size, self.hidden_size)
        self.dropout = nn.Dropout(args.dropout)
        self.cached_zero_vector = nn.Parameter(torch.zeros(self.hidden_size), requires_grad=False)

    def forward(
        self,
        batch,
        features_batch: List[np.ndarray] = None,
        atom_descriptors_batch: List[np.ndarray] = None,
        atom_features_batch: List[np.ndarray] = None,
        bond_features_batch: List[np.ndarray] = None,
    ) -> torch.Tensor:
        # 与 MPN 相同的入口兜底：SMILES 列表 → BatchMolGraph
        if type(batch[0]) != BatchMolGraph:
            batch = [[mols[i] for mols in batch] for i in range(len(batch[0]))]
            batch = [mol2graph(b) for b in batch]
        if len(batch) != 1:
            raise NotImplementedError('GINMolEncoder 只支持 number_of_molecules=1')
        if atom_features_batch is not None or bond_features_batch is not None:
            raise NotImplementedError('GINMolEncoder 未实现自定义原子/键特征')
        if atom_descriptors_batch is not None:
            raise NotImplementedError('GINMolEncoder 未实现 atom_descriptors')
        if self.use_input_features:
            raise NotImplementedError('GINMolEncoder 未实现 use_input_features')

        return self._encode(batch[0])

    def _encode(self, bmg: BatchMolGraph) -> torch.Tensor:
        # 返回的图带 padding：原子 0 为空原子，a_scope 的起点是 1，池化时自然跳过
        f_atoms, f_bonds, a2b, b2a, b2revb, a_scope, b_scope = bmg.get_components(atom_messages=False)
        f_atoms = f_atoms.to(self.device)
        f_bonds = f_bonds.to(self.device)
        b2a = b2a.to(self.device)

        x = self.atom_proj(f_atoms)  # [N_atoms, H]
        e = self.edge_proj(f_bonds)  # [E, H]，每条有向键 = 键特征 + 来源原子特征

        for mlp, eps in zip(self.mlps, self.eps):
            # 入边消息按 b2a（有向边→目标原子）累加到目标原子
            agg = torch.zeros_like(x).index_add_(0, b2a, e)  # [N_atoms, H]
            # GIN 更新式：(1+eps)*x + Σ h_u，再过 MLP；外加残差
            x = x + mlp((1.0 + eps) * x + agg)
            x = self.dropout(x)

        # 分子池化：与 chemprop 一致支持 mean / sum / norm
        mol_vecs = []
        for a_start, a_size in a_scope:
            if a_size == 0:
                mol_vecs.append(self.cached_zero_vector)
            else:
                h = x.narrow(0, a_start, a_size)
                if self.aggregation == 'mean':
                    h = h.sum(dim=0) / a_size
                elif self.aggregation == 'sum':
                    h = h.sum(dim=0)
                else:  # 'norm'
                    h = h.sum(dim=0) / self.aggregation_norm
                mol_vecs.append(h)

        return self.dropout(self.out(torch.stack(mol_vecs)))  # [num_molecules, H]

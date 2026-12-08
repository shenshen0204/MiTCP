from typing import List, Union, Tuple

import numpy as np
import pandas as pd
import json
from rdkit import Chem
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv, GCNConv

from chemprop.models.mpn import MPN
from chemprop.args import TrainArgs
from chemprop.features import BatchMolGraph
from chemprop.nn_utils import get_activation_function, initialize_weights


class MoleculeModel(nn.Module):
    """A :class:`MoleculeModel` is a model which contains a message passing network following by feed-forward layers."""

    def __init__(self, args: TrainArgs):
        """
        :param args: A :class:`~chemprop.args.TrainArgs` object containing model arguments.
        """
        super(MoleculeModel, self).__init__()

        self.classification = args.dataset_type == "classification"
        self.multiclass = args.dataset_type == "multiclass"
        self.loss_function = args.loss_function  # Literal

        if hasattr(args, "train_class_sizes"):
            self.train_class_sizes = args.train_class_sizes
        else:
            self.train_class_sizes = None

        # when using cross entropy losses, no sigmoid or softmax during training. But they are needed for mcc loss.
        # PyTorch 的 CrossEntropyLoss / BCELoss 内部已经自带这套运算（在 logits 上算 log-softmax / sigmoid）
        if self.classification or self.multiclass:
            self.no_training_normalization = args.loss_function in [
                "cross_entropy",
                "binary_cross_entropy",
            ]

        # Q:输出大小为什么等于任务数，而不是类别数呢？
        # A:回归/二分类时每个任务只需 1 个输出（一个实数 / 一个 logit），所以输出维度 = 任务数；
        #   类别数是"每个任务输出几个数"的乘数，只在多分类时乘进来（见下方 if self.multiclass 分支）。
        #   本仓库为 regression，num_tasks 即基因数（978），因为 forward 末尾要对
        #   [B, N_gene, output_size] 取对角，要求 N_gene 与 output_size 相等。

        # args.num_tasks:每个任务要几个输出
        self.output_size = args.num_tasks

        if self.multiclass:
            self.output_size *= args.multiclass_num_classes
        if self.loss_function == "mve":  # Mean Variance Estimation（均值方差估计）
            self.output_size *= 2  # return means and variances
        if (
            self.loss_function == "dirichlet" and self.classification
        ):  # Dirichlet（狄利克雷）分布是概率论与机器学习中极其重要的一个概念。简单来说它是 Beta 分布的多维扩展，专门用来描述“概率的概率分布”。在深度学习和统计建模中，它扮演着连接贝叶斯推断与现代神经网络的关键角色。
            self.output_size *= (
                2  # return dirichlet parameters for positive and negative class
            )
        if (
            self.loss_function == "evidential"
        ):  # Evidential Deep Learning（EDL，证据深度学习）正是 Dirichlet 分布在前沿 AI 理论中最核心、最落地的应用范式。
            self.output_size *= (
                4  # return four evidential parameters: gamma, lambda, alpha, beta
            )

        if self.classification:
            self.sigmoid = nn.Sigmoid()

        if self.multiclass:
            self.multiclass_softmax = nn.Softmax(dim=2)

        if self.loss_function in ["mve", "evidential", "dirichlet"]:
            self.softplus = nn.Softplus()  # softplus(x) = log(1 + eˣ)

        # | loss | 输出里有哪些参数 | 为什么必须 > 0 |
        # | mve | mean + variance | 方差不能为负 |
        # | evidential | mean + gamma(λ) + alpha(α) + beta(β) | 分布参数必须为正 |
        # | dirichlet | 浓度参数 α | 同理 |

        self.create_encoder(args)

        self.create_ffn(args)

        self.gene2id = None
        # ctp:changes in  transcriptional  profiles
        self.gene_ctp_list = None
        self.gene_ctp_ids = None

        self.GCN1 = GCNConv(300, 300)
        self.GCN2 = GCNConv(300, 300)
        self.edge_index = None

        # ?邻接表
        self.extra_data_readin(args)

        self.gene_embedding_layer = nn.Embedding(len(self.gene_ctp_list), 300)
        # self.gene_nets = nn.ModuleList([nn.Linear(100,1) for i in range(len(self.gene_ctp_list))])
        # self.mol_ffn = nn.Linear(2348,300)
        self.ffn1 = nn.Linear(600, 512)
        self.ffn2 = nn.Linear(512, 512)
        self.ffn3 = nn.Linear(512, 512)
        self.ffn4 = nn.Linear(512, 978)
        self.dropout = nn.Dropout(0.2)

        initialize_weights(self)
        self.device = args.device

    def extra_data_readin(self, args: TrainArgs) -> None:  # _g
        train = pd.read_csv(args.save_dir + "/train_full.csv", index_col=0)
        self.gene_ctp_list = list(train.columns)
        self.gene2id = {gene: i for i, gene in enumerate(self.gene_ctp_list)}

        # construct gene coexpression network based on the training data
        correlation_matrix = train.corr(method="pearson")
        corr_threshold = 0.4
        edges = []
        # edge_weight = []
        for i in range(len(correlation_matrix.columns)):
            for j in range(i + 1, len(correlation_matrix.columns)):
                corr = correlation_matrix.iloc[i, j]
                if abs(corr) > corr_threshold:
                    edges.append(
                        (correlation_matrix.columns[i], correlation_matrix.columns[j])
                    )
                    # edge_weight.append(corr)
        edges = np.array(edges)  # (E,2)

        self.gene2id = {gene: i for i, gene in enumerate(self.gene_ctp_list)}
        self.gene_ctp_ids = torch.LongTensor(
            [self.gene2id[gene] for gene in self.gene_ctp_list]
        ).to(args.device)

        edge_index = np.vectorize(self.gene2id.__getitem__)(edges)
        # 将 NumPy 数组（numpy.ndarray）转换为 PyTorch 张量
        edge_index = torch.from_numpy(edge_index.T)  # (2,E)
        edge_index = edge_index.to(torch.long).contiguous()
        self.edge_index = edge_index.to(args.device)

    def create_encoder(self, args: TrainArgs) -> None:
        """
        Creates the message passing encoder for the model.

        :param args: A :class:`~chemprop.args.TrainArgs` object containing model arguments.
        """
        # MPN = Message Passing Network，chemprop 的分子编码器
        # 输入：一个 batch 的分子图，原子特征 [n_atoms, atom_fdim]、键特征 [n_bonds, bond_fdim]
        # 输出：[num_molecules, hidden_size]，即每个分子一个定长嵌入。
        self.encoder = MPN(args)

        if args.checkpoint_frzn is not None:
            if args.freeze_first_only:  # Freeze only the first encoder
                for param in list(self.encoder.encoder.children())[0].parameters():
                    # | 值           | 反向传播时             | 效果             |
                    # | True（默认） | 计算梯度，优化器更新它 | 正常训练 |
                    # | False        | 不计算梯度（.grad 为 None） | 权重冻结，永远不变 |
                    param.requires_grad = False
            else:  # Freeze all encoders
                for param in self.encoder.parameters():
                    param.requires_grad = False

    def create_ffn(self, args: TrainArgs) -> None:
        """
        Creates the feed-forward layers for the model.

        :param args: A :class:`~chemprop.args.TrainArgs` object containing model arguments.
        """
        self.multiclass = args.dataset_type == "multiclass"
        if self.multiclass:
            self.num_classes = args.multiclass_num_classes

        # 第一层 nn.Linear 的输入宽度（in_features）。
        if args.features_only:
            first_linear_dim = args.features_size
        else:
            # 反应物+溶剂
            if args.reaction_solvent:
                first_linear_dim = args.hidden_size + args.hidden_size_solvent
            else:
                # 多分子
                first_linear_dim = args.hidden_size * args.number_of_molecules
            if args.use_input_features:
                # 拼外部分子特征（morgan 等）
                first_linear_dim += args.features_size

        if args.atom_descriptors == "descriptor":
            # 拼原子描述符
            first_linear_dim += args.atom_descriptors_size

        dropout = nn.Dropout(args.dropout)
        activation = get_activation_function(args.activation)

        # Create FFN(Feed-forward Network) layers
        if args.ffn_num_layers == 1:
            ffn = [dropout, nn.Linear(first_linear_dim, self.output_size)]
        else:
            ffn = [dropout, nn.Linear(first_linear_dim, args.ffn_hidden_size)]
            for _ in range(args.ffn_num_layers - 2):
                ffn.extend(
                    [
                        activation,
                        dropout,
                        nn.Linear(args.ffn_hidden_size, args.ffn_hidden_size),
                    ]
                )
            ffn.extend(
                [
                    activation,
                    dropout,
                    nn.Linear(args.ffn_hidden_size, self.output_size),
                ]
            )

        # If spectra model, also include spectra activation
        # "spectra model" 是 chemprop 支持的一类特殊任务——预测质谱/光谱（--dataset_type spectra）。
        # 这类任务的输出是各谱峰强度，必须非负，所以不能直接输出原始线性值。
        if args.dataset_type == "spectra":
            if args.spectra_activation == "softplus":
                spectra_activation = nn.Softplus()
            else:  # default exponential activation which must be made into a custom nn module

                class nn_exp(torch.nn.Module):
                    def __init__(self):
                        super(nn_exp, self).__init__()

                    def forward(self, x):
                        # Sequential 只接受 nn.Module，torch.exp 是普通函数
                        return torch.exp(x)

                spectra_activation = nn_exp()
            ffn.append(spectra_activation)

        # Create FFN model
        self.ffn = nn.Sequential(*ffn)

        # 冻结 self.ffn 的前 N 层
        if args.checkpoint_frzn is not None:
            if args.frzn_ffn_layers > 0:
                for param in list(self.ffn.parameters())[
                    0 : 2 * args.frzn_ffn_layers
                ]:  # Freeze weights and bias for given number of layers
                    param.requires_grad = False

    def fingerprint(
        self,
        batch: Union[
            List[List[str]],
            List[List[Chem.Mol]],  # RDKit 分子对象，输入形态之二
            List[List[Tuple[Chem.Mol, Chem.Mol]]],
            List[BatchMolGraph],
        ],
        features_batch: List[np.ndarray] = None,
        atom_descriptors_batch: List[np.ndarray] = None,
        atom_features_batch: List[np.ndarray] = None,
        bond_features_batch: List[np.ndarray] = None,
        fingerprint_type: str = "MPN",
    ) -> torch.Tensor:
        """
        Encodes the latent representations of the input molecules from intermediate stages of the model.
        # batch 参数支持四种输入形态（SMILES 字符串 / RDKit Mol / 反应物-产物对 / 已 featurize 的 BatchMolGraph）
        :param batch: A list of list of SMILES, a list of list of RDKit molecules, or a
                      list of :class:`~chemprop.features.featurization.BatchMolGraph`.
                      The outer list or BatchMolGraph is of length :code:`num_molecules` (number of datapoints in batch),
                      the inner list is of length :code:`number_of_molecules` (number of molecules per datapoint).
        :param features_batch: A list of numpy arrays containing additional features.
        :param atom_descriptors_batch: A list of numpy arrays containing additional atom descriptors.
        :param fingerprint_type: The choice of which type of latent representation to return as the molecular fingerprint. Currently
                                 supported MPN for the output of the MPNN portion of the model or last_FFN for the input to the final readout layer.
        :return: The latent fingerprint vectors.
        """
        if fingerprint_type == "MPN":
            return self.encoder(
                batch,
                features_batch,
                atom_descriptors_batch,
                atom_features_batch,
                bond_features_batch,
            )
        elif fingerprint_type == "last_FFN":
            return self.ffn[:-1](
                self.encoder(
                    batch,
                    features_batch,
                    atom_descriptors_batch,
                    atom_features_batch,
                    bond_features_batch,
                )
            )
        else:
            raise ValueError(f"Unsupported fingerprint type {fingerprint_type}.")

    def forward(
        self,
        batch: Union[
            List[List[str]],
            List[List[Chem.Mol]],
            List[List[Tuple[Chem.Mol, Chem.Mol]]],
            List[BatchMolGraph],
        ],
        features_batch: List[np.ndarray] = None,
        atom_descriptors_batch: List[np.ndarray] = None,
        atom_features_batch: List[np.ndarray] = None,
        bond_features_batch: List[np.ndarray] = None,
    ) -> torch.FloatTensor:
        """
        Runs the :class:`MoleculeModel` on input.

        :param batch: A list of list of SMILES, a list of list of RDKit molecules, or a
                      list of :class:`~chemprop.features.featurization.BatchMolGraph`.
                      The outer list or BatchMolGraph is of length :code:`num_molecules` (number of datapoints in batch),
                      the inner list is of length :code:`number_of_molecules` (number of molecules per datapoint).
        :param features_batch: A list of numpy arrays containing additional features.
        :param atom_descriptors_batch: A list of numpy arrays containing additional atom descriptors.
        :param atom_features_batch: A list of numpy arrays containing additional atom features.
        :param bond_features_batch: A list of numpy arrays containing additional bond features.
        :return: The output of the :class:`MoleculeModel`, containing a list of property predictions
        """

        # code of chemprop
        # output = self.ffn(self.encoder(batch, features_batch, atom_descriptors_batch,
        #                                atom_features_batch, bond_features_batch))

        # gene embedding？这个注释似乎有问题

        output = self.encoder(
            batch,
            features_batch,
            atom_descriptors_batch,
            atom_features_batch,
            bond_features_batch,
        )  # molecule embedding，给分子的

        # MPN 输出: output.shape 应为 (batch, 300)
        # output = self.mol_ffn(output)
        # output = torch.relu(output)
        batch_size = output.shape[0]

        gene_embeddings = self.gene_embedding_layer(self.gene_ctp_ids)
        gene_embeddings = self.GCN1(gene_embeddings, edge_index=self.edge_index)
        gene_embeddings = self.GCN2(gene_embeddings, edge_index=self.edge_index)
        gene_embeddings = gene_embeddings.unsqueeze(0)
        gene_embeddings = gene_embeddings.repeat(batch_size, 1, 1)

        output = output.unsqueeze(1)
        output = output.repeat(1, len(self.gene_ctp_list), 1)

        gene_mol = torch.cat([gene_embeddings, output], dim=2)  # ATT
        # 配对后: gene_mol.shape 应为 (batch, 978, 600) = 300 基因嵌入 + 300 分子嵌入
        gene_mol = self.ffn1(gene_mol)
        gene_mol = torch.relu(gene_mol)
        gene_mol = self.dropout(gene_mol)
        gene_mol = self.ffn2(gene_mol)
        gene_mol = torch.relu(gene_mol)
        gene_mol = self.dropout(gene_mol)
        gene_mol = self.ffn3(gene_mol)
        gene_mol = torch.relu(gene_mol)
        gene_mol = self.dropout(gene_mol)
        gene_mol = self.ffn4(gene_mol)
        output = torch.diagonal(gene_mol, dim1=-2, dim2=-1)
        # 最终预测: output.shape 应为 (batch, 978)

        if (
            self.classification
            and not (self.training and self.no_training_normalization)
            and self.loss_function != "dirichlet"
        ):
            output = self.sigmoid(output)
        if self.multiclass:
            output = output.reshape(
                (output.shape[0], -1, self.num_classes)
            )  # batch size x num targets x num classes per target
            if (
                not (self.training and self.no_training_normalization)
                and self.loss_function != "dirichlet"
            ):
                output = self.multiclass_softmax(
                    output
                )  # to get probabilities during evaluation, but not during training when using CrossEntropyLoss

        # Modify multi-input loss functions
        if self.loss_function == "mve":
            means, variances = torch.split(output, output.shape[1] // 2, dim=1)
            variances = self.softplus(variances)
            output = torch.cat([means, variances], axis=1)
        if self.loss_function == "evidential":
            means, lambdas, alphas, betas = torch.split(
                output, output.shape[1] // 4, dim=1
            )
            lambdas = self.softplus(lambdas)  # + min_val
            alphas = (
                self.softplus(alphas) + 1
            )  # + min_val # add 1 for numerical contraints of Gamma function
            betas = self.softplus(betas)  # + min_val
            output = torch.cat([means, lambdas, alphas, betas], dim=1)
        if self.loss_function == "dirichlet":
            output = nn.functional.softplus(output) + 1

        return output


class GeneRegressor(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super(GeneRegressor, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        x = self.fc1(x)
        x = torch.relu(x)
        x = self.fc2(x)
        return x


class GeneRegressorList(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, num_genes):
        super(GeneRegressorList, self).__init__()
        self.gene_nets = nn.ModuleList(
            [GeneRegressor(input_dim, hidden_dim, output_dim) for i in range(num_genes)]
        )

    def forward(self, x):  # X:B,G,input_dim
        output = torch.empty([0, len(self.gene_nets)]).cuda()
        for batch in range(x.shape[0]):
            gene_preds = []
            for i, gene_net in enumerate(self.gene_nets):
                gene_pred = gene_net(x[batch][i])  # 输入input_dim,输出output_dim
                gene_preds.append(gene_pred)
            gene_preds = torch.stack(gene_preds, dim=1)  # (output_dim, G)
            output = torch.cat(
                [output, gene_preds], dim=0
            )  # (0,G) 加 (output_dim,G) 得 (output_dim, G)
            # 循环 B 次，每次拼 output_dim 行。最终 (B * output_dim, G)
        return output

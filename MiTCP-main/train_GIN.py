"""版本1（GIN）训练入口：与 train_MiTCP.py 相同设置，但默认写入 checkpoints_gin。

命令行参数可覆盖脚本默认值（重复参数后者生效），例如：
    服务器冒烟：  python -u train_GIN.py --epochs 5 --save_dir checkpoints_gin_smoke
    正式训练：    python -u train_GIN.py
"""

import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = "0"
import chemprop
from cross_validate import cross_validate
from run_training import run_training

arguments = [
    '--data_path', 'ctp_phase1+2.csv',
    '--dataset_type', 'regression',
    '--save_dir', 'checkpoints_gin',
    '--epochs', '400',
    '--batch_size', '256',
    '--num_workers', '0',
    '--dropout', '0.2',
    '--ffn_hidden_size', '512',
    '--ffn_num_layers', '4',
] + sys.argv[1:]

args = chemprop.args.TrainArgs().parse_args(arguments)
args.save_smiles_splits = True
args.save_preds = True
args.loss_function = 'mse_dir'  # MiTCP 自定义损失，不在 chemprop CLI 校验范围内
# args.num_folds = 5   # 5 种子协议时取消注释

mean_score, std_score = cross_validate(args=args, train_func=run_training)

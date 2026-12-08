import os

# 指定当前程序只能使用编号为 0 的 GPU（显卡）
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

# import chemprop _c
from chemprop.args import TrainArgs

from cross_validate import cross_validate
from run_training import run_training

# 定义训练参数
arguments = [
    "--data_path",
    "ctp_phase1+2.csv",
    "--dataset_type",
    "regression",
    "--save_dir",
    "checkpoints",
]

args = TrainArgs().parse_args(arguments)
args.save_smiles_splits = True
args.save_preds = True
args.epochs = 2  # 原文 400；本机只为跑通
args.batch_size = 32  # 原文 256；4GB 显存下 [B,978,978] 中间张量会 OOM
args.num_workers = (
    0  # Windows 无 fork，spawn 子进程会重跑本脚本顶层代码；本脚本无 __main__ 守卫
)
args.dropout = 0.2
args.ffn_hidden_size = 512
args.ffn_num_layers = 4
# args.num_folds = 5
args.loss_function = "mse_dir"
# args.features_generator = ['morgan_count']
mean_score, std_score = cross_validate(args=args, train_func=run_training)

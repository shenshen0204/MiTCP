from typing import List

import torch
from tqdm import tqdm
import numpy as np

from args import PredictArgs, TrainArgs
from model import MoleculeModel
from make_predictions import make_predictions

# 做什么: 推理入口脚本。把三个路径写成假命令行参数, 解析后调用 make_predictions 跑完整个流程。
# 输入: 无(路径写死在 arguments 里)。
# 输出: 无返回值; 副作用是生成 CTP_preds.csv。
# shape: 不涉及张量, 这一步只是配置层。
arguments = [
    "--checkpoint_path",
    "model.pt",
    "--test_path",
    "mol_SMILES.csv",
    "--preds_path",
    "CTP_preds.csv",
    "--num_workers",
    "0",
]

args = PredictArgs().parse_args(arguments)
make_predictions(args=args)

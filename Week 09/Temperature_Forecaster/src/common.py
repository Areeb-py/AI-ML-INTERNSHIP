import json
import random

import numpy as np
import torch

import config


def set_seed(seed=config.SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def save_json(data, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2))


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

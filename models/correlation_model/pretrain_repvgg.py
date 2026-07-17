import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from ..repvgg_deploy import create_RepVGG_B1g2

from utils.storage import load_checkpoint

# Local path or ``hf://<repo_id>/<file>`` URI for the RepVGG image encoder.
DEFAULT_REPVGG_CKPT = os.environ.get(
    "REPVGG_ENCODER_CKPT",
    "./ckpt/repvgg_b1g2_deploy.pth",
)


def init_visual_encoder(ckpt_path=DEFAULT_REPVGG_CKPT):
    model = create_RepVGG_B1g2(deploy=True)
    print("loading state dict for visual_encoder...RepVGG_B1g2")
    state_dict = load_checkpoint(ckpt_path, map_location="cpu")
    msg = model.load_state_dict(state_dict, strict=False)
    print(msg)
    return model

if __name__ == '__main__':
    model = init_visual_encoder()
    x = torch.randn(4,3,224,224)
    y1,y2 = model(x)
    print(x.shape)
    print(y1.shape)
    print(y2.shape)

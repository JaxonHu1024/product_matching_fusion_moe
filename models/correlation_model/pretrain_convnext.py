import os

import torch
import torch.nn as nn
import torch.nn.functional as F
import timm

from utils.storage import load_checkpoint

# Local path or ``hf://<repo_id>/<file>`` URI for the ConvNeXt image encoder.
DEFAULT_CONVNEXT_CKPT = os.environ.get(
    "CONVNEXT_ENCODER_CKPT",
    "./ckpt/convnextv2_base_256d.pt",
)


def init_visual_encoder(ckpt_path=DEFAULT_CONVNEXT_CKPT, pretrained=False):
    model = timm.create_model("convnextv2_base", pretrained=pretrained, num_classes=256)
    print("loading state dict for visual_encoder...convnextv2_base")
    state_dict = load_checkpoint(ckpt_path, map_location="cpu")
    msg = model.load_state_dict(state_dict, strict=False)
    print(msg)
    return model

if __name__ == '__main__':
    model = init_visual_encoder(pretrained=False)
    x = torch.randn(4,3,224,224)
    y = model(x)
    print(x.shape)
    print(y.shape)

import os

import torch
import torch.nn as nn
import torch.nn.functional as F
import timm

from utils.storage import load_checkpoint

# Default checkpoint for the fine-tuned DINOv2 image encoder.
DEFAULT_IMAGE_CKPT = os.environ.get(
    "IMAGE_ENCODER_CKPT",
    "./ckpt/image_dinov2_256.pth",
)


class Dinov2Pretrain(nn.Module):
    """DINOv2 ViT-B/14 backbone with a linear projection head.

    The backbone is provided by ``timm`` (``vit_base_patch14_dinov2``) so the
    repository does not need to vendor the upstream DINOv2 source tree.
    """

    def __init__(self, proj_dim=256, pretrained=False):
        super().__init__()
        self.visual_encoder = timm.create_model(
            "vit_base_patch14_dinov2.lvd142m",
            img_size=224,
            pretrained=pretrained,
            num_classes=0,
        )
        self.proj_head = nn.Linear(self.visual_encoder.num_features, proj_dim)

    def forward(self, img_1):
        image_embeds = self.proj_head(self.visual_encoder(img_1))
        image_feats = F.normalize(image_embeds, p=2, dim=-1)
        return image_feats


def init_visual_encoder(ckpt_path=DEFAULT_IMAGE_CKPT, pretrained=False):
    model = Dinov2Pretrain(pretrained=pretrained)
    print("loading state dict for visual_encoder...Dinov2Pretrain")
    state_dict = load_checkpoint(ckpt_path, map_location="cpu")
    new_state_dict = state_dict.get("model", state_dict)
    # Normalise common wrapper prefixes down to the raw backbone key names.
    new_state_dict = {k.replace('backbone.', ''): v for k, v in new_state_dict.items()}
    new_state_dict = {k.replace('visual_encoder.', ''): v for k, v in new_state_dict.items()}
    new_state_dict = {k.replace('vision_encoder.', ''): v for k, v in new_state_dict.items()}
    # Load backbone weights only; the projection head is trained/loaded later
    # via the full fusion-model checkpoint.
    msg = model.visual_encoder.load_state_dict(new_state_dict, strict=False)
    print(msg)
    return model


if __name__ == '__main__':
    model = Dinov2Pretrain(pretrained=False)
    x = torch.randn(4, 3, 224, 224)
    y = model(x)
    print(x.shape)
    print(y.shape)

import torch
import torch.nn as nn
from functools import partial
from lavis.models.eva_vit import VisionTransformer, interpolate_pos_embed, convert_weights_to_fp16

from utils.storage import load_checkpoint



def create_eva_vit_g(pretrained_file, img_size=224, drop_path_rate=0.4, use_checkpoint=False, precision="fp16"):
    model = VisionTransformer(
        img_size=img_size,
        patch_size=14,
        use_mean_pooling=False,
        embed_dim=1408,
        depth=39,
        num_heads=1408 // 88,
        mlp_ratio=4.3637,
        qkv_bias=True,
        drop_path_rate=drop_path_rate,
        norm_layer=partial(nn.LayerNorm, eps=1e-6),
        use_checkpoint=use_checkpoint,
    )
    state_dict = load_checkpoint(pretrained_file, map_location="cpu")
    interpolate_pos_embed(model, state_dict)

    incompatible_keys = model.load_state_dict(state_dict, strict=False)
    #     print(incompatible_keys)

    if precision == "fp16":
        #         model.to("cuda")
        convert_weights_to_fp16(model)
    return model

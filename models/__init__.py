import torch
import torch.nn as nn

from utils.storage import load_checkpoint

class TimmModel(nn.Module):
    def __init__(self, embed_dim, proj_dim, encoder):
        super().__init__()
        self.vision_encoder = encoder
        self.proj_head = nn.Linear(embed_dim, proj_dim)
        
    def forward(self, img):
        img_feat = self.vision_encoder(img)
        img_feat = self.proj_head(img_feat)
        return img_feat

def get_model(name, ckpt_path=None, model_type='pytorch', device=None):
    if model_type=='onnx':
        import onnxruntime as ort
        providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
        model = ort.InferenceSession(ckpt_path, providers=providers)
        return model

    state_dict = None
    model_dict = None
    if ckpt_path:
        state_dict = load_checkpoint(ckpt_path, map_location='cpu')
    if name =='test':
        from .dummy_model import DummyModel
        model = DummyModel()

    elif name == "vit_base_512d":
        from .vit_albef import VisionTransformer, interpolate_pos_embed
        from functools import partial
        model = VisionTransformer(
            img_size=224, patch_size=16, num_classes=512, embed_dim=768, depth=12, num_heads=12,
            mlp_ratio=4, qkv_bias=True, norm_layer=partial(nn.LayerNorm, eps=1e-6))

    elif name == "vit_base_512d_backbone":
        from .vit_albef import VisionTransformer, interpolate_pos_embed
        from functools import partial
        model = VisionTransformer(
            img_size=224, patch_size=16, num_classes=512, embed_dim=768, depth=12, num_heads=12,
            mlp_ratio=4, qkv_bias=True, norm_layer=partial(nn.LayerNorm, eps=1e-6))
        model_dict = state_dict['state_dict_backbone']

    elif name == 'convnext_base_256d':
        import timm
        model = timm.create_model("convnextv2_base", pretrained=False, num_classes=256)

    elif name == 'distilled_vit_128d':
        from .distilled_vit import VisionTransformer
        from functools import partial
        model = VisionTransformer(
            img_size=224, patch_size=16, num_classes=128, embed_dim=768, depth=12, num_heads=12,
            mlp_ratio=4, qkv_bias=True, norm_layer=partial(nn.LayerNorm, eps=1e-6))
        model_dict = state_dict['state_dict_model']

    elif name == 'vit_large_256d':
        from .vit_large_image_encoder import ImageEncoder
        model = ImageEncoder()
        model = model.model

    elif name=="vit_base_6channel_512d":
        from .vit_albef import VisionTransformer
        from functools import partial
        model = VisionTransformer(
            img_size=224, in_chans=6, patch_size=16, num_classes=512, embed_dim=768, depth=12, num_heads=12,
            mlp_ratio=4, qkv_bias=True, norm_layer=partial(nn.LayerNorm, eps=1e-6))

    elif name=='vit_base_dinov2':
        import timm
        model = timm.create_model(
            'vit_base_patch14_dinov2.lvd142m',
            img_size=224,
            pretrained=False,
        )
    elif name=='repvgg_128':
        from .repvgg import create_RepVGG_B1g2
        model = create_RepVGG_B1g2()
        model_dict = state_dict['state_dict_model']
    elif name=='vit_base_dinov2_256d':
        import timm
        encoder = timm.create_model(
            'vit_base_patch14_dinov2.lvd142m',
            img_size=224,
            pretrained=False,
            num_classes=0,
        )
        model = TimmModel(embed_dim=768, proj_dim=256, encoder=encoder)
    elif name=='multimodal_model':
        from .correlation_model.fusion_models import MyModel
        model = MyModel()
    elif name=='repvgg_deploy':
        from .repvgg_deploy import create_RepVGG_B1g2
        model = create_RepVGG_B1g2(deploy=True)

    else:
        raise ValueError(f"unknown model name: {name!r}")

    if model_dict:
        msg = model.load_state_dict(model_dict, strict=True)
    elif state_dict:
        msg = model.load_state_dict(state_dict, strict=True)
    else:
        msg = 'random init model weight!'
    print(msg)

    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = model.to(device)
    model.eval()
    return model

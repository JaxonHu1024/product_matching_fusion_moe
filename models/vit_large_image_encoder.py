import torch
import torch.nn as nn
import torch.nn.functional as F
import timm

class ImageEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        name = 'vit_large_patch16_224_in21k'
        self.model = timm.create_model(name, pretrained=False, num_classes=256)
    def norm(self, feat):
        return F.normalize(feat, p=2, dim=1)

    def extract_feat(self, x):
        return_feat = self.model.forward(x)
        return self.norm(return_feat)

if __name__ == '__main__':
    model = ImageEncoder()
    print(model)
    x = torch.randn(16,3,224,224)
    print(model.extract_feat(x).shape)
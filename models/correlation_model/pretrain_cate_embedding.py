import os

import torch
import torch.nn as nn
import torch.nn.functional as F

from utils.storage import load_checkpoint

# Local path or ``hf://<repo_id>/<file>`` URI for the category-embedding weights.
DEFAULT_CATE_CKPT = os.environ.get(
    "CATEGORY_EMBEDDING_CKPT",
    "./ckpt/category_embedding.pth",
)


class CateEmbedding(nn.Module):
    def __init__(self, embedding_dim=32):
        super(CateEmbedding, self).__init__()
        self.vocab_size = 1000
        self.embedding_dim = embedding_dim

        self.embedding = nn.Embedding(num_embeddings=self.vocab_size, embedding_dim=self.embedding_dim)

    def forward(self, input_cate_ids):
        return self.embedding(input_cate_ids)

# def init_cate_embedding(freeze=False):
def init_cate_embedding(ckpt_path=DEFAULT_CATE_CKPT, freeze=True):
    model = CateEmbedding()
    print("loading state dict for CateEmbedding...")
    ckpt = load_checkpoint(ckpt_path, map_location="cpu")
    state_dict = {'embedding.weight': ckpt['module.cate_embedding.embedding.weight']}
    msg = model.load_state_dict(state_dict, strict=True)
    print(msg)
    if freeze:
        print('freeze CateEmbedding during training!...')
        for param in model.parameters():
            param.requires_grad = False
    else:
        print('open CateEmbedding during training!...')
    return model

if __name__ == '__main__':
    model = init_cate_embedding()
    x = torch.tensor(2,dtype=torch.int32)
    y = model(x)
    print(x)
    print(y)



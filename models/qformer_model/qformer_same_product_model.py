"""
 Copyright (c) 2023, salesforce.com, inc.
 All rights reserved.
 SPDX-License-Identifier: BSD-3-Clause
 For full license text, see THIRD_PARTY_LICENSES.md in the repository root or https://opensource.org/licenses/BSD-3-Clause
"""
import os

import contextlib
from ctypes import util
from email import utils
import logging
from copy import deepcopy
from pathlib import Path

import torch
import torch.nn as nn
import torch.distributed as dist
# import loralib as lora

import torch.nn.functional as F

from .modules.base_model import BaseModel
from lmm_tokenizer import TOKENIZER_DIR
from utils.storage import load_checkpoint

# from .modules.eva_lora import Eva
from .modules.Qformer import BertConfig, BertLMHeadModel
from transformers import AutoTokenizer

import timm

class FocalLoss(nn.Module):
    def __init__(self, alpha=4, gamma=2, logits=True):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.logits = logits

    def forward(self, inputs, targets):
        weights = torch.where(targets == 1, torch.ones_like(targets) * self.alpha, torch.ones_like(targets))

        if self.logits:
            BCE_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction='none')
        else:
            BCE_loss = F.binary_cross_entropy(inputs, targets, reduction='none')
        
        pt = torch.exp(-BCE_loss)
        F_loss = weights * (1 - pt) ** self.gamma * BCE_loss

        return torch.mean(F_loss)


class DNN(nn.Module):
    def __init__(self, input_dim, hidden_units, activation=nn.ReLU(), dropout=None, flag_last_norm=False):
        super(DNN, self).__init__()
        self.layers = nn.ModuleList()
        self.flag_last_norm = flag_last_norm
        self.activation = activation
        self.batch_norms = nn.ModuleList()
        self.dropouts = nn.ModuleList()

        for i, hidden_unit in enumerate(hidden_units):
            self.layers.append(nn.Linear(input_dim, hidden_unit))
            input_dim = hidden_unit
            if (i + 1) < len(hidden_units) or flag_last_norm:
                self.batch_norms.append(nn.BatchNorm1d(hidden_unit))
            else:
                self.batch_norms.append(None)
            if dropout:
                self.dropouts.append(nn.Dropout(dropout))
            else:
                self.dropouts.append(None)

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            x = layer(x)
            x = self.activation(x)
            if self.batch_norms[i]:
                x = self.batch_norms[i](x)
            if self.dropouts[i]:
                x = self.dropouts[i](x)
        return x

class LayerNorm(nn.LayerNorm):
    """Subclass torch's LayerNorm to handle fp16."""

    def forward(self, x: torch.Tensor):
        orig_type = x.dtype
        ret = super().forward(x.type(torch.float32))
        return ret.type(orig_type)

class AttentionPool(nn.Module):
    def __init__(self, input_size, hidden_size):
        super(AttentionPool, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.fc_1 = nn.Linear(input_size, hidden_size)
        self.fc_2 = nn.Linear(hidden_size, 1)

    def forward(self, x):
        # x has shape (batch_size, seq_len, input_size)
        # Apply linear layer to each sequence element
        u = self.fc_1(x)

        # Compute attention scores
        scores = self.fc_2(torch.tanh(u))
        scores = scores.squeeze(-1)

        # Compute attention weights
        alpha = F.softmax(scores, dim=1)

        # Apply attention weights to sequence elements
        pooled = torch.sum(alpha.unsqueeze(-1) * x, dim=1)

        return pooled

class MLP(nn.Module):
    def __init__(self, input_size, hidden_size):
        super(MLP, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.fc_1 = nn.Linear(input_size, 512)
        self.fc_2 = nn.Linear(512, hidden_size)
        self.bn = nn.BatchNorm1d(512)
        return

    def forward(self, x):
        x = self.fc_1(x)
        x = self.bn(x)
        x = F.relu(x)
        x = self.fc_2(x)
        return x

class FeedForward(nn.Module):
    def __init__(self, input_size):
        super(FeedForward, self).__init__()
        self.input_size = input_size
        self.fc_1 = nn.Linear(input_size, 128)
        self.fc_3 = nn.Linear(128, 64)
        self.fc_4 = nn.Linear(64, 1)

        self.bn1 = nn.BatchNorm1d(128)
        self.bn3 = nn.BatchNorm1d(64)

        return

    def forward(self, x):
        x = self.fc_1(x)
        x = self.bn1(x)
        x = F.relu(x)

        x = self.fc_3(x)
        x = self.bn3(x)
        x = F.relu(x)

        x = self.fc_4(x)
        return x

class CateEmbedding(nn.Module):
    def __init__(self, embedding_dim=32):
        super(CateEmbedding, self).__init__()
        self.vocab_size = 1000  
        self.embedding_dim = embedding_dim  
        
        self.embedding = nn.Embedding(num_embeddings=self.vocab_size, embedding_dim=self.embedding_dim)

    def forward(self, input_cate_ids):
        return self.embedding(input_cate_ids)

class Blip2Qformer(BaseModel):
    """
    BLIP2 first-stage model with Q-former and ViT.
    Supported model types:
        - pretrained: pretrained model with vit-g
        - pretrain_vitL: pretrained model with vit-large
        - coco: fintuned model on coco
    """

    PRETRAINED_MODEL_CONFIG_DICT = {
        "pretrain": "configs/models/blip2/blip2_pretrain.yaml",
        "pretrain_vitL": "configs/models/blip2/blip2_pretrain_vitL.yaml",
        "coco": "configs/models/blip2/blip2_coco.yaml",
    }

    def __init__(
            self,
            num_query_token=32,
            cross_attention_freq=2,
            embed_dim=256,
            max_txt_len=32,
            queue_size=64000,
            momentum=0.95,
            num_features=1024
    ):
        super().__init__()

        self.visual_encoder = timm.create_model(
            "convnextv2_base",
            pretrained=False,
            num_classes=256,
        )
        self.tokenizer = self.init_tokenizer()
        # freeze vison params
        print('freeze vision backbone!')
        for param in self.visual_encoder.parameters():
            param.requires_grad = False

        self.Qformer, self.query_tokens, self.query_tokens_sku, self.query_tokens_distillation, self.query_tokens_generate \
            = self.init_Qformer(
            num_query_token, num_features, cross_attention_freq
        )

        self.Qformer.resize_token_embeddings(30523)

        state_dict = self.Qformer.state_dict()
        for name, param in self.Qformer.named_parameters():
            if "_query" in name:
                key_orig = name.replace("_query", "")
                param.data.copy_(state_dict[key_orig])

        self.vision_proj = nn.Linear(256,embed_dim)
        self.text_proj = nn.Linear(self.Qformer.config.hidden_size, embed_dim)
        fusion_dim = 1024
        self.widedeep = DNN(fusion_dim, hidden_units=[fusion_dim*2,fusion_dim, fusion_dim//2,fusion_dim//4,fusion_dim//8], dropout=0.1, flag_last_norm=True)
        # self.vision_tower = DNN(2*embed_dim, hidden_units=[fusion_dim*2,fusion_dim//2,fusion_dim//4,fusion_dim//8], dropout=0.1, flag_last_norm=True)

        self.temp = nn.Parameter(0.2 * torch.ones([]))
        self.temp_min = nn.Parameter(0.01 * torch.ones([]), requires_grad=False)
        self.max_txt_len = 64
        # self.cos_simi_loss = nn.CosineEmbeddingLoss()
        self.FFN  = FeedForward(fusion_dim//8)

        self.cate_embedding = CateEmbedding()

        return


    def init_tokenizer(self, truncation_side="right"):
        tokenizer = AutoTokenizer.from_pretrained(
            str(TOKENIZER_DIR), truncation_side=truncation_side
        )
        # tokenizer = AutoTokenizer.from_pretrained("jaimin/Gujarati-Model")
        tokenizer.add_special_tokens({"bos_token": "[DEC]"})
        return tokenizer

    def resize_token(self):
        print("tokenizer size is ", len(self.tokenizer))
        self.Qformer.resize_token_embeddings(len(self.tokenizer))
        return

    def maybe_autocast(self, dtype=torch.float16):
        # if on cpu, don't use autocast
        # if on gpu, use autocast with dtype if provided, otherwise use torch.float16
        enable_autocast = self.device != torch.device("cpu")

        if enable_autocast:
            return torch.cuda.amp.autocast(dtype=dtype)
        else:
            return contextlib.nullcontext()

    @classmethod
    def init_Qformer(cls, num_query_token, vision_width, cross_attention_freq=2):
        config_path = Path(__file__).with_name("bert_base_config.json")
        encoder_config = BertConfig.from_json_file(str(config_path))

        encoder_config.encoder_width = vision_width
        # insert cross-attention layer every other block
        encoder_config.add_cross_attention = True
        encoder_config.cross_attention_freq = cross_attention_freq
        encoder_config.query_length = num_query_token
        # Qformer = BertLMHeadModel.from_pretrained(
        #     "bert_base_pytorch_model.pth", config=encoder_config
        # )
        Qformer = BertLMHeadModel(encoder_config)

        query_tokens = nn.Parameter(
            torch.zeros(1, num_query_token, encoder_config.hidden_size)
        )
        query_tokens_sku = nn.Parameter(
            torch.zeros(1, num_query_token, encoder_config.hidden_size)
        )
        query_tokens_distillation = nn.Parameter(
            torch.zeros(1, num_query_token, encoder_config.hidden_size)
        )

        query_tokens_generate = nn.Parameter(
            torch.zeros(1, 257, encoder_config.hidden_size)
        )

        query_tokens.data.normal_(mean=0.0, std=encoder_config.initializer_range)
        query_tokens_sku.data.normal_(mean=0.0, std=encoder_config.initializer_range)
        query_tokens_distillation.data.normal_(mean=0.0, std=encoder_config.initializer_range)
        query_tokens_generate.data.normal_(mean=0.0, std=encoder_config.initializer_range)

        return Qformer, query_tokens, query_tokens_sku, query_tokens_distillation, query_tokens_generate



    def get_text_feature(self, query_ocr_text, recall_ocr_text, image_embed_1):
        query_text_tokens = self.tokenizer(
            query_ocr_text,
            padding="max_length",
            truncation=True,
            max_length=self.max_txt_len,
            return_tensors="pt",
        ).to(image_embed_1.device)
        
        query_text_output = self.Qformer.bert(
            query_text_tokens.input_ids,
            attention_mask=query_text_tokens.attention_mask,
            return_dict=True,
        )
        query_text_feat = F.normalize(
            self.text_proj(query_text_output.last_hidden_state[:, 0, :]), dim=-1
        )

        recall_text_tokens = self.tokenizer(
            recall_ocr_text,
            padding="max_length",
            truncation=True,
            max_length=self.max_txt_len,
            return_tensors="pt",
        ).to(image_embed_1.device)
        
        recall_text_output = self.Qformer.bert(
            recall_text_tokens.input_ids,
            attention_mask=recall_text_tokens.attention_mask,
            return_dict=True,
        )
        recall_text_feat = F.normalize(
            self.text_proj(recall_text_output.last_hidden_state[:, 0, :]), dim=-1
        )
        return query_text_feat, recall_text_feat

    def load_from_pretrained(self, filename):

        checkpoint = load_checkpoint(filename, map_location="cpu")

        state_dict = checkpoint["model"]

        msg = self.load_state_dict(state_dict, strict=False)

        return msg

    def forward(self, samples):
        #get image feature
        # with torch.cuda.amp.autocast():
        image_1 = samples["image_1"]
        image_2 = samples["image_2"]
        labels = samples["label"]
       
        image_embed_1 = self.visual_encoder(image_1)
        image_embed_2 = self.visual_encoder(image_2)


        image_feats_1 = self.vision_proj(image_embed_1)
        image_feats_2 = self.vision_proj(image_embed_2)

        #get text feature
        query_product_name = samples["query_product_name"]
        recall_product_name = samples["recall_product_name"]
        query_text_feat, recall_text_feat = self.get_text_feature(query_product_name, recall_product_name, image_feats_1)

        query_first_category_id = samples["query_first_category_id"]
        # query_cate_id_embedding = self.cate_embedding(query_first_category_id)
        recall_first_category_id = samples["recall_first_category_id"]
        # recall_cate_id_embedding = self.cate_embedding(recall_first_category_id)
        
        # query_feature = torch.cat([image_feats_1, query_text_feat, query_cate_id_embedding], dim = 1)
        # recall_feature = torch.cat([image_feats_2, recall_text_feat, recall_cate_id_embedding], dim = 1)

        query_feature = torch.cat([image_feats_1, query_text_feat], dim = 1)
        recall_feature = torch.cat([image_feats_2, recall_text_feat], dim = 1)

        all_feat = torch.cat([query_feature, recall_feature], dim = 1)

        fusion_feat = self.widedeep(all_feat)
        logits = self.FFN(fusion_feat)

        labels = labels.view(-1,1)

        predictions = torch.sigmoid(logits).squeeze()

                   
        return logits, labels, predictions

    @classmethod
    def from_config(cls, num_query_token=32, cross_attention_freq=2, max_txt_len=32, queue_size=64000):
        model = cls(
            num_query_token=num_query_token,
            cross_attention_freq=cross_attention_freq,
            max_txt_len=max_txt_len,
            queue_size=queue_size
        )
        #model.load_from_pretrained("./pretrain_q_former.pth")
        with torch.no_grad():
            model.query_tokens_sku.copy_(model.query_tokens)
            model.query_tokens_distillation.copy_(model.query_tokens)
        model.resize_token()
        return model

    @torch.no_grad()
    def copy_params(self):
        return

    @torch.no_grad()
    def _momentum_update(self):
        return

    @torch.no_grad()
    def _dequeue_and_enqueue(self, image_feat_1, image_feat_2, idxs=None):
        return

    @torch.no_grad()
    def reset_queue_ptr(self):
        return

    def get_mask_attention(self, inputs, mask_p=0.6):
        batch_size, seq_length, hidden_dim = inputs.size()
        # randomly mask out some positions
        mask_indices = torch.rand(batch_size, seq_length).to(inputs.device)
        mask_indices = mask_indices < 1 - mask_p
        mask_indices = mask_indices.to(inputs.device)
        return mask_indices


def load_model(model_type, is_eval=False, device="cpu", queue_size=64000):
    """
    Load model and its related preprocessors.
    List all available models and types in registry:
    Args:
        name (str): name of the model.
        model_type (str): type of the model.
        is_eval (bool): whether the model is in eval mode. Default: False.
        device (str): device to use. Default: "cpu".
        queue_size(int): queue size.
    Returns:
        model (torch.nn.Module): model.
        vis_processors (dict): preprocessors for visual inputs.
        txt_processors (dict): preprocessors for text inputs.
    """
    model_cls = Blip2Qformer
    # print(model_cls)

    # load model
    model = model_cls.from_config(queue_size=queue_size)

    if is_eval:
        model.eval()
    else:
        model.train()

    if device == "cpu" or device == torch.device("cpu"):
        model = model.float()

    return model.to(device)

def debug():
    ckpt = load_checkpoint('./ckpt/qformer_same_product.pth', map_location="cpu")
    qformer_state_dict = {k.replace('module.Qformer.', ''): v for k, v in ckpt.items() if k.startswith("module.Qformer.")}
    model = load_model(None)
    miss, unexpect = model.Qformer.load_state_dict(qformer_state_dict, strict=True)
    print('---------------------')
    print('miss')
    print(miss)
    print('--------------------')
    print('unexpect')
    print(unexpect)
    print('----------------------')

    sample = {
        "image_1": torch.rand(2,3,224,224),
        "image_2": torch.rand(2,3,224,224),
        "label": torch.tensor([0,1], dtype=torch.float),
        "query_product_name": ["hello","world"],
        "recall_product_name": ["world","hello"],
        "query_first_category_id": torch.tensor([11,22], dtype=torch.int),
        "recall_first_category_id": torch.tensor([26,12], dtype=torch.int)
    }
    logits, labels, predictions = model(sample)
    focal_loss = FocalLoss()
    loss_f = focal_loss(logits, labels)
    print(logits)
    print(labels)
    print(predictions)
    print(loss_f)
    # print(model)

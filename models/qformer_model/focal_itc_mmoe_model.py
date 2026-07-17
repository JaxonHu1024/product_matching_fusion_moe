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
from .modules.base_model import all_gather_with_grad, concat_all_gather
from lmm_tokenizer import TOKENIZER_DIR
from utils.storage import load_checkpoint

from .modules.eva_lora import Eva
from .modules.Qformer import BertConfig, BertLMHeadModel
from transformers import AutoTokenizer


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

class MMOE(nn.Module):
    def __init__(self, input_exp_dim, input_gate_dim, exp_cnt=8, activation=nn.ReLU(), hidden_units=[1024, 512, 256, 128], task_cnt=3, dropout=None):
        super(MMOE, self).__init__()
        self.exp_cnt = exp_cnt
        self.task_cnt = task_cnt

        # Define experts
        self.experts = nn.ModuleList([DNN(input_exp_dim, hidden_units, activation, dropout, flag_last_norm=True) for _ in range(exp_cnt)])

        # Define gates for each task
        self.gates = nn.ModuleList([nn.Linear(input_gate_dim, exp_cnt) for _ in range(task_cnt)])

    def forward(self, input_emb_for_exp, input_emb_for_gate):
        # Get expert outputs
        exp_outputs = [torch.unsqueeze(expert(input_emb_for_exp), 1) for expert in self.experts]
        exp_embedding = torch.cat(exp_outputs, dim=1)  # Shape: (batch_size, exp_cnt, hidden_units[-1])

        task_outputs = []
        for gate in self.gates:
            gates = F.softmax(gate(input_emb_for_gate), dim=1)  # Shape: (batch_size, exp_cnt)
            gates = torch.unsqueeze(gates, 2)  # Shape: (batch_size, exp_cnt, 1)

            # Weighted sum of expert outputs
            output = torch.sum(exp_embedding * gates, dim=1)  # Shape: (batch_size, hidden_units[-1])
            task_outputs.append(output)

        return task_outputs[0]
    
def disabled_train(self, mode=True):
    """Overwrite model.train with this function to make sure train/eval mode
    does not change anymore."""
    return self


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


class IndustryEmbedding(nn.Module):
    def __init__(self, embedding_dim=32):
        super(IndustryEmbedding, self).__init__()
        self.vocab_size = 10  
        self.embedding_dim = embedding_dim  
        
        self.embedding = nn.Embedding(num_embeddings=self.vocab_size, embedding_dim=self.embedding_dim)

    def forward(self, input_indus_ids):
        return self.embedding(input_indus_ids)

class VentureEmbedding(nn.Module):
    def __init__(self, embedding_dim=32):
        super(VentureEmbedding, self).__init__()
        self.vocab_size = 20  
        self.embedding_dim = embedding_dim  
        
        self.embedding = nn.Embedding(num_embeddings=self.vocab_size, embedding_dim=self.embedding_dim)

    def forward(self, input_venture_ids):
        return self.embedding(input_venture_ids)

class CpvLHUC(nn.Module):
    def __init__(self, input_size=64):
        super(CpvLHUC, self).__init__()
        self.input_size = input_size
        self.fc_1 = nn.Linear(input_size, 256)

    def forward(self, cate_id_embedding, industry_id_embedding, query_embedding):
        # Look up the embedding for each id
        gate = torch.cat([cate_id_embedding, industry_id_embedding], dim = 1)
        gate = self.fc_1(gate)
        gate = 2 * torch.sigmoid(gate)

        output = gate * query_embedding

        return output

class CpvLHUCV1(nn.Module):
    def __init__(self, input_size=96):
        super(CpvLHUCV1, self).__init__()
        self.input_size = input_size
        self.fc_1 = nn.Linear(input_size, 256)

    def forward(self, venture_id_embedding, cate_id_embedding, industry_id_embedding, query_embedding):
        # Look up the embedding for each id
        gate = torch.cat([venture_id_embedding, cate_id_embedding, industry_id_embedding], dim = 1)
        gate = self.fc_1(gate)
        gate = 2 * torch.sigmoid(gate)

        output = gate * query_embedding

        return output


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

        self.visual_encoder_v1, self.eva_to_qformer_v1, self.qformer_to_eva, self.ln_vision_v1, self.ln_qformer = self.init_vision_encoder()
        self.tokenizer = self.init_tokenizer()
        # freeze all eva params
        # lora.mark_only_lora_as_trainable(self.visual_encoder_v1)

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

        self.vision_proj = MLP(self.Qformer.config.hidden_size, embed_dim)
        self.text_proj = nn.Linear(self.Qformer.config.hidden_size, embed_dim)

        self.temp = nn.Parameter(0.2 * torch.ones([]))
        self.temp_min = nn.Parameter(0.01 * torch.ones([]), requires_grad=False)
        self.max_txt_len = 64
        self.cos_simi_loss = nn.CosineEmbeddingLoss()
        # self.FFN  = FeedForward(256 * 4 * 3 + 4)
        self.proj_before_mmoe = DNN(embed_dim * 4, hidden_units=[embed_dim*2,embed_dim,embed_dim//2],flag_last_norm=True)
        self.mmoe = MMOE(input_exp_dim = embed_dim * 4 * 2 + 128 + 4, input_gate_dim=embed_dim*2, exp_cnt = 8, activation=nn.ReLU(), hidden_units=[embed_dim*4,embed_dim*2,embed_dim], task_cnt=1, dropout=0.5)
        self.FFN_after_mmoe  = FeedForward(embed_dim)

        self.cate_embedding = CateEmbedding()
        self.industry_embedding = IndustryEmbedding()
        self.venture_embedding = VentureEmbedding()

        self.cpv_lhuc_v1 = CpvLHUCV1()

        return


    def init_tokenizer(self, truncation_side="right"):
        tokenizer = AutoTokenizer.from_pretrained(
            str(TOKENIZER_DIR), truncation_side=truncation_side
        )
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
        Qformer = BertLMHeadModel.from_pretrained(
            "./ckpt/bert-base-uncased",
            config=encoder_config,
            local_files_only=True,
        )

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

    @classmethod
    def init_vision_encoder(cls):
        kwargs = {'img_size': 224, 'patch_size': 14, 'embed_dim': 768, 'depth': 12, 'num_heads': 12,
                  'mlp_ratio': 2.6666666666666665, 'qkv_fused': False, 'swiglu_mlp': True, 'scale_mlp': True,
                  'use_rot_pos_emb': True, 'ref_feat_shape': (16, 16), 'num_classes': 0, 'in_chans': 3}
        #test load vit model para number
        print("load vit para")   
        model = Eva(**kwargs)
        model_dict = model.state_dict()
        print(len(model_dict.items()))
          
        # state_dict = torch.load("eva02_patch14_224.bin", map_location="cpu")
        # model_dict_key = set()
        # for k, _ in state_dict.items():
        #     model_dict_key.add(k)
        # pretrained_model_cross = {
        #     k: v for k, v in model_dict.items()
        #     if (k not in model_dict_key)
        # }
        # print(len(pretrained_model_cross.items()))
        # print(pretrained_model_cross)
        
        # model.load_state_dict(state_dict, strict=False)
        
        eva_to_qformer = nn.Linear(768, 1024)
        qformer_to_eva = nn.Linear(768, 1024)
        ln_vision = LayerNorm(768)
        ln_qformer = LayerNorm(1408)
        return model, eva_to_qformer, qformer_to_eva, ln_vision, ln_qformer


    def get_lvm_embeds(self, image, att=None):
        # if att is not None:
        #     image_embeds = self.visual_encoder_v1.forward_features(image)
        # else:
        #     image_embeds = self.visual_encoder_v1.forward_features(image, attn_mask=att)

        if att is not None:
            with self.maybe_autocast():
                image_embeds = self.visual_encoder_v1.forward_features(image)
        else:
            with self.maybe_autocast():
                image_embeds = self.visual_encoder_v1.forward_features(image, attn_mask=att)

        image_embeds = image_embeds.float()
        return image_embeds

    def get_image_feat(self, image_embeds, query_tokens):
        image_atts = torch.ones(image_embeds.size()[:-1], dtype=torch.long).to(
            image_embeds.device
        )

        image_embeds = self.ln_vision_v1(image_embeds)
        image_embeds = self.eva_to_qformer_v1(image_embeds)

        query_tokens = query_tokens.expand(image_atts.shape[0], -1, -1)

        query_output = self.Qformer.bert(
            query_embeds=query_tokens,
            encoder_hidden_states=image_embeds,
            encoder_attention_mask=image_atts,
            use_cache=True,
            return_dict=True,
        )
        image_feat = self.vision_proj(
            query_output.pooler_output
        )
        image_feat = F.normalize(image_feat, dim=-1)

        return image_feat

    def forward(self, samples):
        #get image feature
        # with torch.cuda.amp.autocast():
        image_1 = samples["image_1"]
        image_2 = samples["image_2"]
        labels = samples["label"]
       
        image_embed_1 = self.get_lvm_embeds(image_1)
        image_embed_2 = self.get_lvm_embeds(image_2)


        image_feats_1 = self.get_image_feat(
            image_embed_1,
            self.query_tokens)

        image_feats_2 = self.get_image_feat(
            image_embed_2,
            self.query_tokens
        )
        #get text feature
        query_ocr_text = samples["query_ocr_text"]
        recall_ocr_text = samples["recall_ocr_text"]
        query_text_feat, recall_text_feat = self.get_text_feature(query_ocr_text, recall_ocr_text, image_feats_1)

        #get cpv feature
        query_cpv = samples["query_cpv"]
        recall_cpv = samples["recall_cpv"]
        query_cpv_feat, recall_cpv_feat = self.get_text_feature(query_cpv, recall_cpv, image_feats_1)

        #get industry name feature
        query_industry_name = samples["query_industry_name"]
        recall_industry_name = samples["recall_industry_name"]
        query_industry_name_feat, recall_industry_name_feat = self.get_text_feature(query_industry_name, recall_industry_name, image_feats_1)

        #cpv feature lhuc 
        venture_id = samples["venture"]
        venture_id_embedding = self.venture_embedding(venture_id)


        query_first_category_id = samples["query_first_category_id"]
        query_industry_id = samples["query_industry_id"]
        query_cate_id_embedding = self.cate_embedding(query_first_category_id)
        query_industry_id_embedding = self.industry_embedding(query_industry_id)
        query_cpv_feat = self.cpv_lhuc_v1(venture_id_embedding, query_cate_id_embedding, query_industry_id_embedding, query_cpv_feat)

        recall_first_category_id = samples["recall_first_category_id"]
        recall_industry_id = samples["recall_industry_id"]
        recall_cate_id_embedding = self.cate_embedding(recall_first_category_id)
        recall_industry_id_embedding = self.industry_embedding(recall_industry_id)
        recall_cpv_feat = self.cpv_lhuc_v1(venture_id_embedding, recall_cate_id_embedding, recall_industry_id_embedding, recall_cpv_feat)


        #get product name feature
        query_product_name = samples["query_product_name"]
        recall_product_name = samples["recall_product_name"]
        query_product_feat, recall_product_feat = self.get_text_feature(query_product_name, recall_product_name, image_feats_1)

        image_cross_score = torch.sum(image_feats_1 * image_feats_2, dim=1, keepdim=True)
        text_cross_score = torch.sum(query_text_feat * recall_text_feat, dim=1, keepdim=True)
        cpv_cross_score = torch.sum(query_cpv_feat * recall_cpv_feat, dim=1, keepdim=True)
        name_cross_score = torch.sum(query_product_feat * recall_product_feat, dim=1, keepdim=True)
        
        query_feature = torch.cat([image_feats_1, query_text_feat, query_cpv_feat, query_product_feat], dim = 1)
        recall_feature = torch.cat([image_feats_2, recall_text_feat, recall_cpv_feat, recall_product_feat], dim = 1)
        diff_feature = self.proj_before_mmoe(torch.abs(query_feature - recall_feature)) 

        all_feature = torch.cat([query_feature, recall_feature, diff_feature, image_cross_score, text_cross_score, cpv_cross_score, name_cross_score], dim = 1)

        # mmoe layer
        mmoe_feature = self.mmoe(input_emb_for_exp = all_feature, input_emb_for_gate = torch.cat([query_industry_name_feat, recall_industry_name_feat], dim = 1))
        
        #mlp layer get logit
        logits = self.FFN_after_mmoe(mmoe_feature)

        labels = labels.view(-1,1)

        predictions = torch.sigmoid(logits).squeeze()
                   
        return logits, labels, predictions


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


"""Fusion models for same-product (query vs. recall) scoring.

This module unifies what were previously two separate model files. It exposes a
single :func:`get_model` registry that covers both the multi-modal fusion
models (image + text encoders) and the image-only / feature-only variants.

Weights for the underlying encoders are loaded lazily by the ``init_*`` helpers
in the sibling ``pretrain_*`` modules.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..layers import DNN, DNN_X, DNN_X_BN, CateEmbedding
from .pretrain_image import init_visual_encoder
from .pretrain_text import init_text_encoder
from .pretrain_convnext import init_visual_encoder as init_convnext


def get_pretrain_model(name):
    if name == 'dinov2':
        from .pretrain_image import init_visual_encoder
        return init_visual_encoder()
    elif name == 'convnext':
        from .pretrain_convnext import init_visual_encoder
        return init_visual_encoder()
    elif name == 'repvgg':
        from .pretrain_repvgg import init_visual_encoder
        return init_visual_encoder()
    elif name == 'bert':
        from .pretrain_text import init_text_encoder
        return init_text_encoder()
    elif name == 'cate_embedding':
        from .pretrain_cate_embedding import init_cate_embedding
        return init_cate_embedding()
    else:
        print(f'model_name: {name} not support!!!')


# ---------------------------------------------------------------------------
# Multi-modal fusion models (image + text), with DINOv2/ConvNeXt image encoders
# ---------------------------------------------------------------------------

# (query_img256 + query_title256)x2
class MyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.visual_encoder = init_visual_encoder()
        self.text_encoder = init_text_encoder()
        self.fusion_head = DNN(1024, [512, 128, 16, 1], dropout=None)

    def forward(self, sample):
        query_img = sample["image_1"]
        recall_img = sample["image_2"]
        label = sample["label"]
        query_title = sample["query_product_name"]
        recall_title = sample["recall_product_name"]

        query_feature = self.extract_mm_feat(query_img, query_title)
        recall_feature = self.extract_mm_feat(recall_img, recall_title)
        merge_feature = torch.cat([query_feature, recall_feature], dim=1)

        logit = self.fusion_head(merge_feature)
        label = label.view(-1, 1)
        prediction = torch.sigmoid(logit).squeeze()

        return logit, label, prediction

    def extract_mm_feat(self, img, text):
        vision_feat = self.visual_encoder(img)
        text_feat = self.text_encoder(text)
        mm_feat = F.normalize(torch.cat((vision_feat, text_feat), -1), dim=-1)
        return mm_feat

# (query_img256 + query_title256 + query_cate32)x2
class MyModel2(nn.Module):
    def __init__(self):
        super().__init__()
        self.visual_encoder = init_visual_encoder()
        self.text_encoder = init_text_encoder()
        self.fusion_head = DNN(1088, [512, 128, 16, 1], dropout=None)
        self.cate_embedding = CateEmbedding()

    def forward(self, sample):
        query_img = sample["image_1"]
        recall_img = sample["image_2"]
        label = sample["label"]
        query_title = sample["query_product_name"]
        recall_title = sample["recall_product_name"]

        query_first_category_id = sample["query_first_category_id"]
        query_cate_id_embedding = self.cate_embedding(query_first_category_id)

        recall_first_category_id = sample["recall_first_category_id"]
        recall_cate_id_embedding = self.cate_embedding(recall_first_category_id)

        query_feature = torch.cat([self.extract_mm_feat(query_img, query_title), query_cate_id_embedding], dim=1)
        recall_feature = torch.cat([self.extract_mm_feat(recall_img, recall_title), recall_cate_id_embedding], dim=1)
        merge_feature = torch.cat([query_feature, recall_feature], dim=1)

        logit = self.fusion_head(merge_feature)
        label = label.view(-1, 1)
        prediction = torch.sigmoid(logit).squeeze()

        return logit, label, prediction

    def extract_mm_feat(self, img, text):
        vision_feat = self.visual_encoder(img)
        text_feat = self.text_encoder(text)
        mm_feat = F.normalize(torch.cat((vision_feat, text_feat), -1), dim=-1)
        return mm_feat

# (query_img256 + query_title256)x2 + img_score1 + text_score1
class MyModel3(nn.Module):
    def __init__(self):
        super().__init__()
        self.visual_encoder = init_visual_encoder()
        self.text_encoder = init_text_encoder()
        self.fusion_head = DNN(1026, [512, 256, 128, 64, 1], dropout=None)

    def forward(self, sample):
        query_img = sample["image_1"]
        recall_img = sample["image_2"]
        label = sample["label"]
        query_title = sample["query_product_name"]
        recall_title = sample["recall_product_name"]

        query_img_feat, query_text_feat = self.extract_feat(query_img, query_title)
        recall_img_feat, recall_text_feat = self.extract_feat(recall_img, recall_title)

        image_cross_score = torch.sum(query_img_feat * recall_img_feat, dim=1, keepdim=True)
        text_cross_score = torch.sum(query_text_feat * recall_text_feat, dim=1, keepdim=True)

        query_feat = torch.cat([query_img_feat, query_text_feat], dim=1)
        recall_feat = torch.cat([recall_img_feat, recall_text_feat], dim=1)

        merge_feature = torch.cat([query_feat, recall_feat, image_cross_score, text_cross_score], dim=1)

        logit = self.fusion_head(merge_feature)
        label = label.view(-1, 1)
        prediction = torch.sigmoid(logit).squeeze()

        return logit, label, prediction

    def extract_feat(self, img, text):
        vision_feat = self.visual_encoder(img)
        text_feat = self.text_encoder(text)
        return vision_feat, text_feat

# (query_img256 + query_title256)x2 ->512->128->16 + img_score1 + text_score1
class MyModel4(nn.Module):
    def __init__(self):
        super().__init__()
        self.visual_encoder = init_visual_encoder()
        self.text_encoder = init_text_encoder()
        self.fusion_head = DNN_X()

    def forward(self, sample):
        query_img = sample["image_1"]
        recall_img = sample["image_2"]
        label = sample["label"]
        query_title = sample["query_product_name"]
        recall_title = sample["recall_product_name"]

        query_img_feat, query_text_feat = self.extract_feat(query_img, query_title)
        recall_img_feat, recall_text_feat = self.extract_feat(recall_img, recall_title)

        image_cross_score = torch.sum(query_img_feat * recall_img_feat, dim=1, keepdim=True)
        text_cross_score = torch.sum(query_text_feat * recall_text_feat, dim=1, keepdim=True)

        query_feat = torch.cat([query_img_feat, query_text_feat], dim=1)
        recall_feat = torch.cat([recall_img_feat, recall_text_feat], dim=1)

        merge_feature = torch.cat([query_feat, recall_feat], dim=1)

        logit = self.fusion_head(merge_feature, image_cross_score, text_cross_score)
        label = label.view(-1, 1)
        prediction = torch.sigmoid(logit).squeeze()

        return logit, label, prediction

    def extract_feat(self, img, text):
        vision_feat = self.visual_encoder(img)
        text_feat = self.text_encoder(text)
        return vision_feat, text_feat

# (query_img256 + query_title256)x2 + img_score1 + text_score1, ConvNeXt image encoder
class MyModel3Convnext(nn.Module):
    def __init__(self):
        super().__init__()
        self.visual_encoder = init_convnext()
        self.text_encoder = init_text_encoder()
        self.fusion_head = DNN(1026, [512, 256, 128, 64, 1], dropout=None)

    def forward(self, sample):
        query_img = sample["image_1"]
        recall_img = sample["image_2"]
        label = sample["label"]
        query_title = sample["query_product_name"]
        recall_title = sample["recall_product_name"]

        query_img_feat, query_text_feat = self.extract_feat(query_img, query_title)
        recall_img_feat, recall_text_feat = self.extract_feat(recall_img, recall_title)

        image_cross_score = torch.sum(query_img_feat * recall_img_feat, dim=1, keepdim=True)
        text_cross_score = torch.sum(query_text_feat * recall_text_feat, dim=1, keepdim=True)

        query_feat = torch.cat([query_img_feat, query_text_feat], dim=1)
        recall_feat = torch.cat([recall_img_feat, recall_text_feat], dim=1)

        merge_feature = torch.cat([query_feat, recall_feat, image_cross_score, text_cross_score], dim=1)

        logit = self.fusion_head(merge_feature)
        label = label.view(-1, 1)
        prediction = torch.sigmoid(logit).squeeze()

        return logit, label, prediction

    def extract_feat(self, img, text):
        vision_feat = F.normalize(self.visual_encoder(img), dim=-1)
        text_feat = self.text_encoder(text)
        return vision_feat, text_feat

# (query_img256 + query_title256)x2 ->512->128->16 + img_score1 + text_score1, ConvNeXt image encoder
class MyModel4Convnext(nn.Module):
    def __init__(self):
        super().__init__()
        self.visual_encoder = init_convnext()
        self.text_encoder = init_text_encoder()
        self.fusion_head = DNN_X_BN()

    def forward(self, sample):
        query_img = sample["image_1"]
        recall_img = sample["image_2"]
        label = sample["label"]
        query_title = sample["query_product_name"]
        recall_title = sample["recall_product_name"]

        query_img_feat, query_text_feat = self.extract_feat(query_img, query_title)
        recall_img_feat, recall_text_feat = self.extract_feat(recall_img, recall_title)

        image_cross_score = torch.sum(query_img_feat * recall_img_feat, dim=1, keepdim=True)
        text_cross_score = torch.sum(query_text_feat * recall_text_feat, dim=1, keepdim=True)

        query_feat = torch.cat([query_img_feat, query_text_feat], dim=1)
        recall_feat = torch.cat([recall_img_feat, recall_text_feat], dim=1)

        merge_feature = torch.cat([query_feat, recall_feat], dim=1)

        logit = self.fusion_head(merge_feature, image_cross_score, text_cross_score)
        label = label.view(-1, 1)
        prediction = torch.sigmoid(logit).squeeze()

        return logit, label, prediction

    def extract_feat(self, img, text):
        vision_feat = F.normalize(self.visual_encoder(img), dim=-1)
        text_feat = self.text_encoder(text)
        return vision_feat, text_feat

# (query_img256 + query_title256)x2, ConvNeXt image encoder
class ConvnextBertMLP1024(nn.Module):
    def __init__(self):
        super().__init__()
        self.visual_encoder = init_convnext()
        self.text_encoder = init_text_encoder()
        self.fusion_head = DNN(1024, [512, 128, 16, 1], dropout=None)

    def forward(self, sample):
        query_img = sample["image_1"]
        recall_img = sample["image_2"]
        label = sample["label"]
        query_title = sample["query_product_name"]
        recall_title = sample["recall_product_name"]

        query_img_feat, query_text_feat = self.extract_feat(query_img, query_title)
        recall_img_feat, recall_text_feat = self.extract_feat(recall_img, recall_title)

        query_feat = torch.cat([query_img_feat, query_text_feat], dim=1)
        recall_feat = torch.cat([recall_img_feat, recall_text_feat], dim=1)

        merge_feature = torch.cat([query_feat, recall_feat], dim=1)

        logit = self.fusion_head(merge_feature)
        label = label.view(-1, 1)
        prediction = torch.sigmoid(logit).squeeze()

        return logit, label, prediction

    def extract_feat(self, img, text):
        vision_feat = F.normalize(self.visual_encoder(img), dim=-1)
        text_feat = self.text_encoder(text)
        return vision_feat, text_feat


# ---------------------------------------------------------------------------
# Encoder-registry based fusion models (RepVGG / ConvNeXt / BERT / category)
# ---------------------------------------------------------------------------

class ImageTitleEval(nn.Module):
    def __init__(self, visual_encoder_name='repvgg', text_encoder_name='bert'):
        super().__init__()
        self.visual_encoder = get_pretrain_model(visual_encoder_name)
        self.text_encoder = get_pretrain_model(text_encoder_name)

    def forward(self, sample):
        query_img = sample["image_1"]
        recall_img = sample["image_2"]
        label = sample["label"]
        query_title = sample["query_product_name"]
        recall_title = sample["recall_product_name"]

        query_img_feat, query_text_feat = self.extract_feat(query_img, query_title)
        recall_img_feat, recall_text_feat = self.extract_feat(recall_img, recall_title)

        query_feature = torch.cat([query_img_feat, query_text_feat], dim=1)
        recall_feature = torch.cat([recall_img_feat, recall_text_feat], dim=1)
        merge_feature = torch.cat([query_feature, recall_feature], dim=1)

        logit = self.fusion_head(merge_feature)
        label = label.view(-1, 1)
        prediction = torch.sigmoid(logit).squeeze()

        return logit, label, prediction

    def extract_mm_feat(self, img, text):
        with torch.no_grad():
            vision_feat = self.visual_encoder(img)[1]
            text_feat = self.text_encoder(text)
            mm_feat = F.normalize(torch.cat((vision_feat, text_feat), -1), dim=-1)
            return mm_feat


# only image (query_img512 + doc_img512)
class OnlyImage(nn.Module):
    def __init__(self, visual_encoder_name='repvgg'):
        super().__init__()
        self.visual_encoder = get_pretrain_model(visual_encoder_name)
        self.fusion_head = DNN(1024, [512, 256, 64, 1])

    def forward(self, sample):
        query_img = sample["image_1"]
        recall_img = sample["image_2"]
        label = sample["label"]

        query_feature = self.extract_img_feat(query_img)
        recall_feature = self.extract_img_feat(recall_img)
        merge_feature = torch.cat([query_feature, recall_feature], dim=1)

        logit = self.fusion_head(merge_feature)
        label = label.view(-1, 1)
        prediction = torch.sigmoid(logit).squeeze()

        return logit, label, prediction

    def extract_img_feat(self, img):
        # use 512d
        vision_feat = self.visual_encoder(img)[1]
        return vision_feat

# only image (query_img512 + doc_img512)
class ImageScore(nn.Module):
    def __init__(self, visual_encoder_name='repvgg'):
        super().__init__()
        self.visual_encoder = get_pretrain_model(visual_encoder_name)
        self.fusion_head = DNN(1025, [512, 256, 64, 1])

    def forward(self, sample):
        query_img = sample["image_1"]
        recall_img = sample["image_2"]
        label = sample["label"]

        query_feature = self.extract_img_feat(query_img)
        recall_feature = self.extract_img_feat(recall_img)
        image_cross_score = torch.sum(query_feature * recall_feature, dim=1, keepdim=True)
        merge_feature = torch.cat([query_feature, recall_feature, image_cross_score], dim=1)

        logit = self.fusion_head(merge_feature)
        label = label.view(-1, 1)
        prediction = torch.sigmoid(logit).squeeze()

        return logit, label, prediction

    def extract_img_feat(self, img):
        # use 512d
        vision_feat = self.visual_encoder(img)[1]
        return vision_feat

# query_img512 + doc_img512 + query_title256 + doc_title256
class ImageTitleV1(nn.Module):
    def __init__(self, visual_encoder_name='repvgg', text_encoder_name='bert'):
        super().__init__()
        self.visual_encoder = get_pretrain_model(visual_encoder_name)
        self.text_encoder = get_pretrain_model(text_encoder_name)
        self.fusion_head = DNN(1536, [768, 384, 96, 1])

    def forward(self, sample):
        query_img = sample["image_1"]
        recall_img = sample["image_2"]
        label = sample["label"]
        query_title = sample["query_product_name"]
        recall_title = sample["recall_product_name"]

        query_img_feat, query_text_feat = self.extract_feat(query_img, query_title)
        recall_img_feat, recall_text_feat = self.extract_feat(recall_img, recall_title)

        query_feature = torch.cat([query_img_feat, query_text_feat], dim=1)
        recall_feature = torch.cat([recall_img_feat, recall_text_feat], dim=1)
        merge_feature = torch.cat([query_feature, recall_feature], dim=1)

        logit = self.fusion_head(merge_feature)
        label = label.view(-1, 1)
        prediction = torch.sigmoid(logit).squeeze()

        return logit, label, prediction

    def extract_feat(self, img, text):
        vision_feat = self.visual_encoder(img)[1]
        text_feat = self.text_encoder(text)
        return vision_feat, text_feat

# (query_img512 + doc_img512) + (query_title256 + doc_title256)
class ImageTitleV2(nn.Module):
    def __init__(self, visual_encoder_name='repvgg', text_encoder_name='bert'):
        super().__init__()
        self.visual_encoder = get_pretrain_model(visual_encoder_name)
        self.text_encoder = get_pretrain_model(text_encoder_name)
        self.vision_head = DNN(1024, [512, 256, 64])
        self.text_head = DNN(512, [256, 128, 32])
        self.fusion_head = DNN(96, [32, 1])

    def forward(self, sample):
        query_img = sample["image_1"]
        recall_img = sample["image_2"]
        label = sample["label"]
        query_title = sample["query_product_name"]
        recall_title = sample["recall_product_name"]

        query_img_feat, query_text_feat = self.extract_feat(query_img, query_title)
        recall_img_feat, recall_text_feat = self.extract_feat(recall_img, recall_title)

        img_feature = self.vision_head(torch.cat([query_img_feat, recall_img_feat], dim=1))
        text_feature = self.text_head(torch.cat([query_text_feat, recall_text_feat], dim=1))
        merge_feature = torch.cat([img_feature, text_feature], dim=1)

        logit = self.fusion_head(merge_feature)
        label = label.view(-1, 1)
        prediction = torch.sigmoid(logit).squeeze()

        return logit, label, prediction

    def extract_feat(self, img, text):
        vision_feat = self.visual_encoder(img)[1]
        text_feat = self.text_encoder(text)
        return vision_feat, text_feat

# concat (query_img512 + query_title256)x2 + img_score1 + text_score1
class ImageTitleScoreV1(nn.Module):
    def __init__(self, visual_encoder_name='repvgg', text_encoder_name='bert'):
        super().__init__()
        self.visual_encoder = get_pretrain_model(visual_encoder_name)
        self.text_encoder = get_pretrain_model(text_encoder_name)
        self.fusion_head = DNN(1538, [768, 384, 96, 1], dropout=0.2)

    def forward(self, sample):
        query_img = sample["image_1"]
        recall_img = sample["image_2"]
        label = sample["label"]
        query_title = sample["query_product_name"]
        recall_title = sample["recall_product_name"]

        query_img_feat, query_text_feat = self.extract_feat(query_img, query_title)
        recall_img_feat, recall_text_feat = self.extract_feat(recall_img, recall_title)

        image_cross_score = torch.sum(query_img_feat * recall_img_feat, dim=1, keepdim=True)
        text_cross_score = torch.sum(query_text_feat * recall_text_feat, dim=1, keepdim=True)

        query_feat = torch.cat([query_img_feat, query_text_feat], dim=1)
        recall_feat = torch.cat([recall_img_feat, recall_text_feat], dim=1)

        merge_feature = torch.cat([query_feat, recall_feat, image_cross_score, text_cross_score], dim=1)

        logit = self.fusion_head(merge_feature)
        label = label.view(-1, 1)
        prediction = torch.sigmoid(logit).squeeze()

        return logit, label, prediction

    def extract_feat(self, img, text):
        vision_feat = self.visual_encoder(img)[1]
        text_feat = self.text_encoder(text)
        return vision_feat, text_feat

    @torch.no_grad()
    def extract_tf_feat(self, sample):
        query_img = sample["image_1"]
        recall_img = sample["image_2"]
        label = sample["label"]
        query_title = sample["query_product_name"]
        recall_title = sample["recall_product_name"]

        query_img_feat, query_text_feat = self.extract_feat(query_img, query_title)
        recall_img_feat, recall_text_feat = self.extract_feat(recall_img, recall_title)
        return query_img_feat, query_text_feat, recall_img_feat, recall_text_feat


# only image (query_img512 + doc_img512 + convnext256 + convnext256)
class ImageConvnext(nn.Module):
    def __init__(self, visual_encoder_name='repvgg', visual_encoder_name2='convnext'):
        super().__init__()
        self.visual_encoder = get_pretrain_model(visual_encoder_name)
        self.visual_encoder2 = get_pretrain_model(visual_encoder_name2)
        self.fusion_head = DNN(1536, [768, 384, 96, 1])

    def forward(self, sample):
        query_img = sample["image_1"]
        recall_img = sample["image_2"]
        label = sample["label"]

        q512, q256 = self.extract_img_feat(query_img)
        r512, r256 = self.extract_img_feat(recall_img)
        merge_feature = torch.cat([q512, q256, r512, r256], dim=1)

        logit = self.fusion_head(merge_feature)
        label = label.view(-1, 1)
        prediction = torch.sigmoid(logit).squeeze()

        return logit, label, prediction

    def extract_img_feat(self, img):
        vision_feat1 = self.visual_encoder(img)[1]
        vision_feat2 = self.visual_encoder2(img)
        vision_feat2 = F.normalize(vision_feat2, dim=-1)
        return vision_feat1, vision_feat2

class ImageConvnextScore(nn.Module):
    def __init__(self, visual_encoder_name='repvgg', visual_encoder_name2='convnext'):
        super().__init__()
        self.visual_encoder = get_pretrain_model(visual_encoder_name)
        self.visual_encoder2 = get_pretrain_model(visual_encoder_name2)
        self.fusion_head = DNN(1538, [768, 384, 96, 1])

    def forward(self, sample):
        query_img = sample["image_1"]
        recall_img = sample["image_2"]
        label = sample["label"]

        q512, q256 = self.extract_img_feat(query_img)
        r512, r256 = self.extract_img_feat(recall_img)
        online_cross_score = torch.sum(q512 * r512, dim=1, keepdim=True)
        convnext_cross_score = torch.sum(q256 * r256, dim=1, keepdim=True)
        merge_feature = torch.cat([q512, q256, r512, r256, online_cross_score, convnext_cross_score], dim=1)

        logit = self.fusion_head(merge_feature)
        label = label.view(-1, 1)
        prediction = torch.sigmoid(logit).squeeze()

        return logit, label, prediction

    def extract_img_feat(self, img):
        vision_feat1 = self.visual_encoder(img)[1]
        vision_feat2 = self.visual_encoder2(img)
        vision_feat2 = F.normalize(vision_feat2, dim=-1)
        return vision_feat1, vision_feat2

# (query_img512 + query_cate32)*2
class ImageCateFeat(nn.Module):
    def __init__(self, visual_encoder_name='repvgg', cate_embedding_name='cate_embedding'):
        super().__init__()
        self.visual_encoder = get_pretrain_model(visual_encoder_name)
        self.cate_embedding = get_pretrain_model(cate_embedding_name)
        self.fusion_head = DNN(1088, [512, 256, 64, 1])

    def forward(self, sample):
        query_img = sample["image_1"]
        recall_img = sample["image_2"]
        label = sample["label"]

        query_first_category_id = sample["query_first_category_id"]
        query_cate_id_embedding = self.cate_embedding(query_first_category_id)

        recall_first_category_id = sample["recall_first_category_id"]
        recall_cate_id_embedding = self.cate_embedding(recall_first_category_id)

        query_feature = self.extract_img_feat(query_img)
        recall_feature = self.extract_img_feat(recall_img)
        merge_feature = torch.cat([query_feature, query_cate_id_embedding, recall_feature, recall_cate_id_embedding], dim=1)

        logit = self.fusion_head(merge_feature)
        label = label.view(-1, 1)
        prediction = torch.sigmoid(logit).squeeze()

        return logit, label, prediction

    def extract_img_feat(self, img):
        vision_feat = self.visual_encoder(img)[1]
        return vision_feat

# (query_img512 )*2 + 1score
class ImageCateScore(nn.Module):
    def __init__(self, visual_encoder_name='repvgg', cate_embedding_name='cate_embedding'):
        super().__init__()
        self.visual_encoder = get_pretrain_model(visual_encoder_name)
        self.cate_embedding = get_pretrain_model(cate_embedding_name)
        self.fusion_head = DNN(1025, [512, 256, 64, 1])

    def forward(self, sample):
        query_img = sample["image_1"]
        recall_img = sample["image_2"]
        label = sample["label"]

        query_first_category_id = sample["query_first_category_id"]
        query_cate_id_embedding = self.cate_embedding(query_first_category_id)

        recall_first_category_id = sample["recall_first_category_id"]
        recall_cate_id_embedding = self.cate_embedding(recall_first_category_id)

        query_feature = self.extract_img_feat(query_img)
        recall_feature = self.extract_img_feat(recall_img)
        cate_cross_score = torch.sum(query_cate_id_embedding * recall_cate_id_embedding, dim=1, keepdim=True)
        merge_feature = torch.cat([query_feature, recall_feature, cate_cross_score], dim=1)

        logit = self.fusion_head(merge_feature)
        label = label.view(-1, 1)
        prediction = torch.sigmoid(logit).squeeze()

        return logit, label, prediction

    def extract_img_feat(self, img):
        vision_feat = self.visual_encoder(img)[1]
        return vision_feat

class ImageCateFeatScore(nn.Module):
    def __init__(self, visual_encoder_name='repvgg', cate_embedding_name='cate_embedding'):
        super().__init__()
        self.visual_encoder = get_pretrain_model(visual_encoder_name)
        self.cate_embedding = get_pretrain_model(cate_embedding_name)
        self.fusion_head = DNN(1090, [512, 256, 64, 1])

    def forward(self, sample):
        query_img = sample["image_1"]
        recall_img = sample["image_2"]
        label = sample["label"]

        query_first_category_id = sample["query_first_category_id"]
        query_cate_id_embedding = self.cate_embedding(query_first_category_id)

        recall_first_category_id = sample["recall_first_category_id"]
        recall_cate_id_embedding = self.cate_embedding(recall_first_category_id)

        query_feature = self.extract_img_feat(query_img)
        recall_feature = self.extract_img_feat(recall_img)
        image_cross_score = torch.sum(query_feature * recall_feature, dim=1, keepdim=True)
        cate_cross_score = torch.sum(query_cate_id_embedding * recall_cate_id_embedding, dim=1, keepdim=True)
        merge_feature = torch.cat([query_feature, query_cate_id_embedding, recall_feature, recall_cate_id_embedding, cate_cross_score, image_cross_score], dim=1)

        logit = self.fusion_head(merge_feature)
        label = label.view(-1, 1)
        prediction = torch.sigmoid(logit).squeeze()

        return logit, label, prediction

    def extract_img_feat(self, img):
        vision_feat = self.visual_encoder(img)[1]
        return vision_feat

class ImageTitleScoreV2(nn.Module):
    def __init__(self, visual_encoder_name='repvgg', text_encoder_name='bert'):
        super().__init__()
        self.visual_encoder = get_pretrain_model(visual_encoder_name)
        self.text_encoder = get_pretrain_model(text_encoder_name)
        self.vision_head = DNN(1024, [512, 256, 64])
        self.text_head = DNN(512, [256, 128, 32])
        self.fusion_head = DNN(98, [32, 1])

    def forward(self, sample):
        query_img = sample["image_1"]
        recall_img = sample["image_2"]
        label = sample["label"]
        query_title = sample["query_product_name"]
        recall_title = sample["recall_product_name"]

        query_img_feat, query_text_feat = self.extract_feat(query_img, query_title)
        recall_img_feat, recall_text_feat = self.extract_feat(recall_img, recall_title)
        image_cross_score = torch.sum(query_img_feat * recall_img_feat, dim=1, keepdim=True)
        text_cross_score = torch.sum(query_text_feat * recall_text_feat, dim=1, keepdim=True)

        img_feature = self.vision_head(torch.cat([query_img_feat, recall_img_feat], dim=1))
        text_feature = self.text_head(torch.cat([query_text_feat, recall_text_feat], dim=1))
        merge_feature = torch.cat([img_feature, text_feature, image_cross_score, text_cross_score], dim=1)

        logit = self.fusion_head(merge_feature)
        label = label.view(-1, 1)
        prediction = torch.sigmoid(logit).squeeze()

        return logit, label, prediction

    def extract_feat(self, img, text):
        vision_feat = self.visual_encoder(img)[1]
        text_feat = self.text_encoder(text)
        return vision_feat, text_feat

class ImageTitleCateScore(nn.Module):
    def __init__(self, visual_encoder_name='repvgg', text_encoder_name='bert', cate_embedding_name='cate_embedding'):
        super().__init__()
        self.visual_encoder = get_pretrain_model(visual_encoder_name)
        self.text_encoder = get_pretrain_model(text_encoder_name)
        self.cate_embedding = get_pretrain_model(cate_embedding_name)
        self.fusion_head = DNN(1603, [768, 384, 96, 1])

    def forward(self, sample):
        query_img = sample["image_1"]
        recall_img = sample["image_2"]
        label = sample["label"]
        query_title = sample["query_product_name"]
        recall_title = sample["recall_product_name"]

        query_first_category_id = sample["query_first_category_id"]
        query_cate_id_embedding = self.cate_embedding(query_first_category_id)

        recall_first_category_id = sample["recall_first_category_id"]
        recall_cate_id_embedding = self.cate_embedding(recall_first_category_id)

        query_img_feat, query_text_feat = self.extract_feat(query_img, query_title)
        recall_img_feat, recall_text_feat = self.extract_feat(recall_img, recall_title)

        image_cross_score = torch.sum(query_img_feat * recall_img_feat, dim=1, keepdim=True)
        text_cross_score = torch.sum(query_text_feat * recall_text_feat, dim=1, keepdim=True)
        cate_cross_score = torch.sum(query_cate_id_embedding * recall_cate_id_embedding, dim=1, keepdim=True)

        query_feat = torch.cat([query_img_feat, query_text_feat, query_cate_id_embedding], dim=1)
        recall_feat = torch.cat([recall_img_feat, recall_text_feat, recall_cate_id_embedding], dim=1)

        merge_feature = torch.cat([query_feat, recall_feat, image_cross_score, text_cross_score, cate_cross_score], dim=1)

        logit = self.fusion_head(merge_feature)
        label = label.view(-1, 1)
        prediction = torch.sigmoid(logit).squeeze()

        return logit, label, prediction

    def extract_feat(self, img, text):
        vision_feat = self.visual_encoder(img)[1]
        text_feat = self.text_encoder(text)
        return vision_feat, text_feat

# only image (query_img512 + doc_img512)
class OnlyImageX(nn.Module):
    def __init__(self, visual_encoder_name='repvgg'):
        super().__init__()
        self.visual_encoder = get_pretrain_model(visual_encoder_name)
        self.fusion_head = DNN(1025, [512, 256, 64, 1])

    def forward(self, sample):
        query_img = sample["image_1"]
        recall_img = sample["image_2"]
        label = sample["label"]

        query_feature = self.extract_img_feat(query_img)
        recall_feature = self.extract_img_feat(recall_img)
        sum_feature = query_feature + recall_feature
        diff_feature = query_feature - recall_feature
        image_cross_score = torch.sum(query_feature * recall_feature, dim=1, keepdim=True)
        merge_feature = torch.cat([sum_feature, diff_feature, image_cross_score], dim=1)

        logit = self.fusion_head(merge_feature)
        label = label.view(-1, 1)
        prediction = torch.sigmoid(logit).squeeze()

        return logit, label, prediction

    def extract_img_feat(self, img):
        vision_feat = self.visual_encoder(img)[1]
        return vision_feat


class ImageConvnextTitleScore(nn.Module):
    def __init__(self, visual_encoder_name='repvgg', visual_encoder_name2='convnext', text_encoder_name='bert'):
        super().__init__()
        self.visual_encoder = get_pretrain_model(visual_encoder_name)
        self.visual_encoder2 = get_pretrain_model(visual_encoder_name2)
        self.text_encoder = get_pretrain_model(text_encoder_name)
        self.fusion_head = DNN(2051, [1024, 512, 128, 1], dropout=0.2)

    def forward(self, sample):
        query_img = sample["image_1"]
        recall_img = sample["image_2"]
        label = sample["label"]
        query_title = sample["query_product_name"]
        recall_title = sample["recall_product_name"]

        query_img_feat, query_img_feat2, query_text_feat = self.extract_feat(query_img, query_title)
        recall_img_feat, recall_img_feat2, recall_text_feat = self.extract_feat(recall_img, recall_title)

        image_cross_score = torch.sum(query_img_feat * recall_img_feat, dim=1, keepdim=True)
        image_cross_score2 = torch.sum(query_img_feat2 * recall_img_feat2, dim=1, keepdim=True)
        text_cross_score = torch.sum(query_text_feat * recall_text_feat, dim=1, keepdim=True)

        query_feat = torch.cat([query_img_feat, query_img_feat2, query_text_feat], dim=1)
        recall_feat = torch.cat([recall_img_feat, recall_img_feat2, recall_text_feat], dim=1)

        merge_feature = torch.cat([query_feat, recall_feat, image_cross_score, image_cross_score2, text_cross_score], dim=1)

        logit = self.fusion_head(merge_feature)
        label = label.view(-1, 1)
        prediction = torch.sigmoid(logit).squeeze()

        return logit, label, prediction

    def extract_feat(self, img, text):
        vision_feat = self.visual_encoder(img)[1]
        vision_feat2 = self.visual_encoder2(img)
        vision_feat2 = F.normalize(vision_feat2, dim=-1)
        text_feat = self.text_encoder(text)
        return vision_feat, vision_feat2, text_feat


class OnlyMlp(nn.Module):
    def __init__(self):
        super().__init__()
        self.fusion_head = DNN(1538, [768, 384, 96, 1], dropout=0.2)

    def forward(self, sample):
        feat = sample["feat"]
        label = sample["label"]
        logit = self.fusion_head(feat)
        label = label.view(-1, 1)
        prediction = torch.sigmoid(logit).squeeze()

        return logit, label, prediction


# Unified registry. Keys prefixed with the historical `img_title*` names map to
# the multi-modal fusion models; the CamelCase keys map to the encoder-registry
# based variants.
model_classes = {
    # multi-modal fusion models (image + text encoders)
    'img_title': MyModel,
    'img_title_cate': MyModel2,
    'img_title_cross': MyModel3,
    'img_title_shortcut': MyModel4,
    'img_title_shortcut_convnext': MyModel4Convnext,
    'img_title_cross_convnext': MyModel3Convnext,
    'convnext_bert_1024': ConvnextBertMLP1024,
    # encoder-registry based variants
    'OnlyImage': OnlyImage,                           # online 512 img feat
    'ImageConvnext': ImageConvnext,                   # online 512 img feat + convnext 256 feat
    'ImageScore': ImageScore,                         # online 512 img feat + online score
    'ImageConvnextScore': ImageConvnextScore,         # online 512 img feat + convnext 256 feat + scores
    'ImageTitleV1': ImageTitleV1,                     # online 512 img feat + bert 256 text feat
    'ImageTitleV2': ImageTitleV2,                     # dnn(img)64d + dnn(text)32d
    'ImageTitleScoreV1': ImageTitleScoreV1,           # online 512 img feat + bert 256 text feat + img score + text score
    'ImageTitleScoreV2': ImageTitleScoreV2,           # dnn(img)64d + dnn(text)32d + img score + text score
    'ImageCateFeat': ImageCateFeat,                   # online 512 img feat + cate 32d
    'ImageCateScore': ImageCateScore,                 # online 512 img feat + cate score
    'ImageCateFeatScore': ImageCateFeatScore,         # online 512 img feat + cate 32d + img score + cate score
    'ImageTitleCateScore': ImageTitleCateScore,       # online 512 img feat + bert 256 text feat + cate 32d + scores
    'OnlyImageX': OnlyImageX,                          # online 512 img feat (sum, diff, dot)
    'ImageTitleEval': ImageTitleEval,                  # for eval
    'ImageConvnextTitleScore': ImageConvnextTitleScore,  # online 512 + convnext 256 + bert 256 + scores
    'OnlyMlp': OnlyMlp,
}


def get_model(name):
    """Instantiate a fusion model by its registry name."""
    if name not in model_classes:
        raise ValueError(f"unknown fusion model name: {name!r}")
    return model_classes[name]()

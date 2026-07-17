# Product Matching Fusion MoE（商品同款融合 MoE）

[English](./README.md) | 简体中文

Product Matching Fusion MoE 是用于图像搜索相关性的多模态**同款判别**模型。模型融合图像、
商品标题等特征，并通过融合层与 Mixture-of-Experts 风格的打分机制，预测查询商品与
召回商品是否为同款。

## 特性

- **多模态融合**：支持图像 embedding、商品标题和可选的类目特征。
- **多种骨干网络**：支持 ViT、EVA、DINOv2、RepVGG、ConvNeXt 和 BERT。
- **完整流程**：覆盖成对样本训练、特征模型训练、评测、模型集成评测，以及 ONNX /
  TensorFlow 导出工具。
- **本地数据工作流**：所有数据集入口均从本地 CSV/TSV 清单和本地图片文件读取数据。

## 安装

环境要求：

- Python 3.8 或更高版本
- PyTorch 2.0 或更高版本
- 训练和评测建议使用 CUDA

```bash
pip install -r requirements.txt
# 或
pip install -e .
```

可选组件：

```bash
pip install -e '.[qformer]'  # Q-Former / EVA 模型变体
pip install -e '.[deploy]'   # ONNX 与 TensorFlow 导出工具
```

## 项目结构

| 路径 | 说明 |
| --- | --- |
| `models/` | 模型定义与模型工厂。 |
| `models/correlation_model/` | 融合模型及图像、文本、类目编码器。 |
| `models/qformer_model/` | 基于 Q-Former / EVA 的模型变体。 |
| `dataloader/` | 本地成对样本和流式清单数据集。 |
| `train/` | 成对样本、特征模型和基线模型训练入口。 |
| `eval/` | 融合模型、图像模型、ONNX、多模态和集成评测脚本。 |
| `deploy/` | 模型导出与部署工具。 |
| `utils/local_data.py` | 本地 CSV/TSV 清单与图片路径校验工具。 |
| `lmm_tokenizer/` | Q-Former 模型变体使用的 tokenizer 资源。 |

## 本地资源

### 模型资源

BERT 目录必须位于本地，并包含 tokenizer 文件、`bert_config.json` 和模型权重：

```bash
export BERT_BASE_DIR=/path/to/bert-base-uncased
```

融合模型编码器检查点默认位于 `./ckpt/`，可通过以下环境变量配置为自己的本地文件：

```bash
export IMAGE_ENCODER_CKPT=/path/to/image_dinov2_256.pth
export TEXT_ENCODER_CKPT=/path/to/multimodal_text_encoder.pth
export CONVNEXT_ENCODER_CKPT=/path/to/convnextv2_base_256d.pt
export REPVGG_ENCODER_CKPT=/path/to/repvgg_b1g2_deploy.pth
export CATEGORY_EMBEDDING_CKPT=/path/to/category_embedding.pth
```

`utils/storage.py` 支持本地检查点文件和固定版本的公开 Hugging Face 引用：

```text
./ckpt/model.pth
hf://<namespace>/<repository>@<40-character-commit>/<filename>
```

Hugging Face 引用必须固定为 40 位 commit；下载不使用认证令牌，检查点以仅 tensor 的
反序列化方式加载。

### 数据路径规则

所有数据集清单都必须是带表头的本地 `.csv` 或 `.tsv` 文件。

- 图片字段必须是本地文件系统路径，不支持 URL 或内嵌数据。
- 支持绝对图片路径。
- 相对图片路径以 `--image-root` 为根目录；未提供时以清单文件所在目录为根目录。
- 相对路径不能越出图片根目录，包括通过符号链接越界的情况。
- 所有图片路径必须解析为已存在的普通文件。

请将数据、检查点、实验产物和凭据置于版本控制之外。仓库自带的 `.gitignore` 已忽略
常见的本地数据与模型输出路径。

## 清单格式

### 成对训练与特征导出

`train/train.py` 和 `train/get_pt_feat.py` 使用以下**固定列顺序**。表头名称用于说明，
实际约定是列顺序。

| 索引 | 列名 | 说明 |
| ---: | --- | --- |
| 0 | `query_id` | 可选的本地标识。 |
| 1 | `query_image` | 本地查询图片路径。 |
| 2 | `query_title` | 查询商品标题。 |
| 3 | `query_crop` | `left,top,right,bottom`；使用 `--crop` 时生效。 |
| 4 | `recall_id` | 可选的本地标识。 |
| 5 | `recall_title` | 召回商品标题。 |
| 6 | `recall_image` | 本地召回图片路径。 |
| 7 | `label` | `same_product`、`similar`、`unrelated` 或 `title_mismatch`。 |
| 8 | `query_category_id` | 可选的查询商品类目标识。 |
| 9 | `recall_category_id` | 可选的召回商品类目标识。 |
| 10 | `recall_crop` | `left,top,right,bottom`；使用 `--crop` 时生效。 |

成对训练中，`same_product` 为正样本，其余受支持标签为负样本。

### 评测

图像模型和融合模型评测使用以下**固定列顺序**：

| 索引 | 列名 | 说明 |
| ---: | --- | --- |
| 0 | `query_id` | 可选的本地标识。 |
| 1 | `query_title` | 查询商品标题。 |
| 2 | `query_image` | 本地查询图片路径。 |
| 3 | `query_crop` | `left,top,right,bottom`；使用 `--crop` 时生效。 |
| 4 | `recall_id` | 可选的本地标识。 |
| 5 | `recall_title` | 召回商品标题。 |
| 6 | `recall_image` | 本地召回图片路径。 |
| 7 | `recall_crop` | `left,top,right,bottom`；使用 `--crop` 时生效。 |
| 8 | `label` | `same_product`、`similar`、`unrelated` 或 `title_mismatch`。 |
| 9 | `query_category_id` | 可选的查询商品类目标识。 |
| 10 | `recall_category_id` | 可选的召回商品类目标识。 |

评测中，`same_product` 在两项指标中均为正样本；`similar` 在严格指标中为负样本，在
相关商品指标中为正样本。

### 流式基线清单

`train/train_baseline.py --manifest-type image-title` 需要：

```text
label,query_image,recall_image,query_title,recall_title,query_category_id,recall_category_id
```

`--manifest-type multi-modal` 需要：

```text
sample_id,label,query_image,recall_image,query_ocr_text,recall_ocr_text,query_sale_properties,recall_sale_properties,query_product_name,recall_product_name,query_industry_name,recall_industry_name,query_category_id,recall_category_id,venture
```

### 特征模型清单

`train/train_feat.py` 读取本地 CSV/TSV，且必须包含以下表头。每个特征向量使用 `0x1d`
分隔浮点数：

```text
query_image_feature,recall_image_feature,query_text_feature,recall_text_feature,label
```

`train/get_pt_feat.py` 可从成对训练清单直接生成该格式。

## 使用方式

### 训练融合模型

使用 `torchrun` 启动分布式训练：

```bash
torchrun --nproc_per_node=1 train/train.py \
  --train-manifest ./data/train_pairs.csv \
  --image-root ./data/images \
  --crop \
  --batch_size 128 \
  --epoch_num 5 \
  --lr 1e-5 \
  --model_name img_title \
  --save_to ./exp/run1
```

可添加 `--eval-manifest ./data/eval_pairs.csv`；如评测图片根目录不同，再添加
`--eval-image-root ./data/eval_images`，即可在每个 epoch 后进行评测。

### 导出特征并训练特征模型

```bash
python train/get_pt_feat.py \
  --input-manifest ./data/train_pairs.csv \
  --image-root ./data/images \
  --crop \
  --model-name ImageTitleScoreV1 \
  --output-csv ./data/train_features.csv

torchrun --nproc_per_node=1 train/train_feat.py \
  --train-manifest ./data/train_features.csv \
  --model_name OnlyMlp \
  --save_to ./exp/feature-run1
```

### 训练流式基线

```bash
torchrun --nproc_per_node=1 train/train_baseline.py \
  --manifest-type image-title \
  --train-manifest ./data/baseline_pairs.tsv \
  --image-root ./data/images \
  --model_name img_title \
  --save_to ./exp/baseline-run1
```

### 评测

融合模型评测：

```bash
python eval/eval_moe.py img_title ./exp/run1/0.pth \
  --eval-manifest ./data/eval_pairs.csv \
  --image-root ./data/images \
  --crop
```

图像模型评测：

```bash
python eval/eval_online.py repvgg_deploy ./ckpt/repvgg_b1g2_deploy.pth \
  --eval-manifest ./data/eval_pairs.csv \
  --image-root ./data/images
```

ONNX 评测：

```bash
python eval/eval_onnx.py \
  --model repvgg_deploy \
  --ckpt ./deploy/model.onnx \
  --eval-manifest ./data/eval_pairs.csv \
  --image-root ./data/images
```

可通过 `python <script> --help` 查看完整参数，包括模型集成和多模态评测。

## 许可

本项目采用 Apache-2.0 许可，详见 `LICENSE`。第三方归属和许可文本见 `NOTICE` 与
`THIRD_PARTY_LICENSES.md`。

## 安全

如需负责任地报告安全漏洞，请参阅 `SECURITY.md`。

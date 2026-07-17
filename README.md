# Product Matching Fusion MoE

English | [简体中文](./README_zh.md)

Product Matching Fusion MoE is a multi-modal **same-product discrimination**
model for image-search relevance. It combines image and product-title features,
then uses fusion and Mixture-of-Experts-style scoring to estimate whether a
query item and a recalled item are the same product.

## Highlights

- **Multi-modal fusion** — image embeddings, product titles, and optional
  category features.
- **Multiple backbones** — ViT, EVA, DINOv2, RepVGG, ConvNeXt, and BERT.
- **Training to deployment** — pair-model training, feature-model training,
  evaluation, ensemble evaluation, and ONNX / TensorFlow export utilities.
- **Local data workflow** — every dataset entry point reads a local CSV/TSV
  manifest and local image files.

## Install

Requirements:

- Python 3.8 or newer
- PyTorch 2.0 or newer
- CUDA is recommended for model training and evaluation

```bash
pip install -r requirements.txt
# or
pip install -e .
```

Optional components:

```bash
pip install -e '.[qformer]'  # Q-Former / EVA variants
pip install -e '.[deploy]'   # ONNX and TensorFlow export utilities
```

## Project Layout

| Path | Description |
| --- | --- |
| `models/` | Model definitions and model factories. |
| `models/correlation_model/` | Fusion models and image/text/category encoders. |
| `models/qformer_model/` | Q-Former / EVA model variants. |
| `dataloader/` | Local pair and streaming-manifest datasets. |
| `train/` | Pair-model, feature-model, and baseline training entry points. |
| `eval/` | Fusion, image-model, ONNX, multi-modal, and ensemble evaluation. |
| `deploy/` | Model-export and deployment utilities. |
| `utils/local_data.py` | Local CSV/TSV manifest and image-path validation. |
| `lmm_tokenizer/` | Tokenizer assets used by Q-Former variants. |

## Local Assets

### Model resources

The BERT directory is always local. It must contain the tokenizer files,
`bert_config.json`, and model weights:

```bash
export BERT_BASE_DIR=/path/to/bert-base-uncased
```

The fusion-model encoder checkpoints default to files under `./ckpt/`. Point
them at your own files with these optional environment variables:

```bash
export IMAGE_ENCODER_CKPT=/path/to/image_dinov2_256.pth
export TEXT_ENCODER_CKPT=/path/to/multimodal_text_encoder.pth
export CONVNEXT_ENCODER_CKPT=/path/to/convnextv2_base_256d.pt
export REPVGG_ENCODER_CKPT=/path/to/repvgg_b1g2_deploy.pth
export CATEGORY_EMBEDDING_CKPT=/path/to/category_embedding.pth
```

`utils/storage.py` accepts local checkpoint files and immutable public
Hugging Face references:

```text
./ckpt/model.pth
hf://<namespace>/<repository>@<40-character-commit>/<filename>
```

Pinned Hugging Face references are downloaded without an authentication token,
and checkpoints are loaded with tensor-only deserialization.

### Dataset-path rules

All dataset manifests are local `.csv` or `.tsv` files with a header row.

- Image values must be local filesystem paths, never URLs or inline payloads.
- Absolute image paths are accepted.
- Relative image paths resolve under `--image-root`; when it is omitted, they
  resolve under the manifest's directory.
- A relative path cannot escape its image root, including through a symbolic
  link.
- Every image path must resolve to an existing regular file.

Keep data, checkpoints, experiment outputs, and credentials out of version
control. The supplied `.gitignore` excludes common local-data and model-output
paths.

## Manifest Schemas

### Pair training and feature export

`train/train.py` and `train/get_pt_feat.py` use this ordered schema. The
header names are descriptive; the column order is the contract.

| Index | Column | Description |
| ---: | --- | --- |
| 0 | `query_id` | Optional local identifier. |
| 1 | `query_image` | Local query image path. |
| 2 | `query_title` | Query product title. |
| 3 | `query_crop` | `left,top,right,bottom`; used with `--crop`. |
| 4 | `recall_id` | Optional local identifier. |
| 5 | `recall_title` | Recalled product title. |
| 6 | `recall_image` | Local recalled-image path. |
| 7 | `label` | `same_product`, `similar`, `unrelated`, or `title_mismatch`. |
| 8 | `query_category_id` | Optional query category identifier. |
| 9 | `recall_category_id` | Optional recalled category identifier. |
| 10 | `recall_crop` | `left,top,right,bottom`; used with `--crop`. |

`same_product` is positive. The other supported labels are negative for pair
training.

### Evaluation

Image and fusion evaluation scripts use the following ordered schema:

| Index | Column | Description |
| ---: | --- | --- |
| 0 | `query_id` | Optional local identifier. |
| 1 | `query_title` | Query product title. |
| 2 | `query_image` | Local query image path. |
| 3 | `query_crop` | `left,top,right,bottom`; used with `--crop`. |
| 4 | `recall_id` | Optional local identifier. |
| 5 | `recall_title` | Recalled product title. |
| 6 | `recall_image` | Local recalled-image path. |
| 7 | `recall_crop` | `left,top,right,bottom`; used with `--crop`. |
| 8 | `label` | `same_product`, `similar`, `unrelated`, or `title_mismatch`. |
| 9 | `query_category_id` | Optional query category identifier. |
| 10 | `recall_category_id` | Optional recalled category identifier. |

For evaluation, `same_product` is positive in both reported metrics.
`similar` is negative in the strict metric and positive in the related-product
metric.

### Streaming baseline manifests

`train/train_baseline.py --manifest-type image-title` expects:

```text
label,query_image,recall_image,query_title,recall_title,query_category_id,recall_category_id
```

`--manifest-type multi-modal` expects:

```text
sample_id,label,query_image,recall_image,query_ocr_text,recall_ocr_text,query_sale_properties,recall_sale_properties,query_product_name,recall_product_name,query_industry_name,recall_industry_name,query_category_id,recall_category_id,venture
```

### Feature-model manifests

`train/train_feat.py` consumes a local CSV/TSV with these required header
names. Each feature vector is a `0x1d`-separated list of floats.

```text
query_image_feature,recall_image_feature,query_text_feature,recall_text_feature,label
```

`train/get_pt_feat.py` produces this schema directly from a pair-training
manifest.

## Usage

### Train a fusion model

Launch distributed training with `torchrun`:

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

Add `--eval-manifest ./data/eval_pairs.csv` and, if needed,
`--eval-image-root ./data/eval_images` to evaluate after each epoch.

### Export and train feature-only models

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

### Train a streaming baseline

```bash
torchrun --nproc_per_node=1 train/train_baseline.py \
  --manifest-type image-title \
  --train-manifest ./data/baseline_pairs.tsv \
  --image-root ./data/images \
  --model_name img_title \
  --save_to ./exp/baseline-run1
```

### Evaluate

Fusion-model evaluation:

```bash
python eval/eval_moe.py img_title ./exp/run1/0.pth \
  --eval-manifest ./data/eval_pairs.csv \
  --image-root ./data/images \
  --crop
```

Image-model evaluation:

```bash
python eval/eval_online.py repvgg_deploy ./ckpt/repvgg_b1g2_deploy.pth \
  --eval-manifest ./data/eval_pairs.csv \
  --image-root ./data/images
```

ONNX evaluation:

```bash
python eval/eval_onnx.py \
  --model repvgg_deploy \
  --ckpt ./deploy/model.onnx \
  --eval-manifest ./data/eval_pairs.csv \
  --image-root ./data/images
```

Run `python <script> --help` for the full option list, including ensemble and
multi-modal evaluation.

## License

This project is released under the Apache-2.0 license. See `LICENSE`.
Third-party attribution and license texts are available in `NOTICE` and
`THIRD_PARTY_LICENSES.md`.

## Security

For responsible vulnerability reporting, see `SECURITY.md`.

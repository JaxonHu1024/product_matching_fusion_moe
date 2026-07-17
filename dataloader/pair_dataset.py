import numpy as np
import torch
import re
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image
import mmh3
import torch.nn.functional as F

from utils.local_data import (
    LocalDataError,
    read_local_manifest,
    resolve_image_path,
    row_error,
)

# Annotation string -> binary label. "same_product" is positive; everything
# else (similar / unrelated / title-mismatch) is negative.
ANNO2LABEL = {
    'same_product': 1,
    'similar': 0,
    'unrelated': 0,
    'title_mismatch': 0,
}


def hash_to_bucket(string, seed=42, bucket_size=10000):
    hash_value = mmh3.hash(string, seed=seed)
    hash_value = abs(hash_value)
    bucket_index = hash_value % bucket_size
    return bucket_index

def pre_caption(caption, max_words=72):
    caption = re.sub(
        r"([\[\]!{}\"()*#&;~_])",
        " ",
        caption.lower(),
    )
    caption = re.sub(
        r"\s{2,}",
        " ",
        caption,
    )
    caption = caption.rstrip("\n")
    caption = caption.strip(" ")

    # truncate caption
    caption_words = caption.split(" ")
    if len(caption_words) > max_words:
        caption = " ".join(caption_words[: max_words])
    return caption


def _read_pair_manifest(file_path):
    manifest_path, _, rows = read_local_manifest(
        file_path,
        minimum_columns=11,
    )
    records = [
        (row_number, row)
        for row_number, row in enumerate(rows, start=2)
        if row[7].strip().lower() != "invalid"
    ]
    if not records:
        raise LocalDataError("dataset manifest has no supported pair records")
    return manifest_path, records


def _load_rgb_image(image_path):
    with Image.open(image_path) as image:
        return image.convert("RGB")


def _parse_crop(crop_text, row_number, field_name):
    try:
        crop = [int(float(value)) for value in crop_text.split(",")]
    except (TypeError, ValueError) as exc:
        raise row_error(row_number, field_name, exc) from exc
    if len(crop) != 4:
        raise LocalDataError(
            f"invalid dataset manifest row {row_number}, field {field_name}: "
            "expected four crop coordinates"
        )
    return crop


def _load_pair_images(info, manifest_path, image_root, crop, row_number):
    try:
        query_path = resolve_image_path(
            info[1],
            manifest_path=manifest_path,
            image_root=image_root,
        )
    except LocalDataError as exc:
        raise row_error(row_number, "query_image", exc) from exc

    try:
        recall_path = resolve_image_path(
            info[6],
            manifest_path=manifest_path,
            image_root=image_root,
        )
    except LocalDataError as exc:
        raise row_error(row_number, "recall_image", exc) from exc

    try:
        query_image = _load_rgb_image(query_path)
        recall_image = _load_rgb_image(recall_path)
    except (OSError, ValueError) as exc:
        raise row_error(row_number, "image", exc) from exc

    if crop:
        query_image = query_image.crop(_parse_crop(info[3], row_number, "query_crop"))
        recall_image = recall_image.crop(
            _parse_crop(info[10], row_number, "recall_crop")
        )
    return query_image, recall_image


def _pair_metadata(info, row_number):
    annotation = info[7].strip().lower()
    if annotation not in ANNO2LABEL:
        raise LocalDataError(
            f"invalid dataset manifest row {row_number}, field label"
        )
    label = float(ANNO2LABEL[annotation])
    query_product_name = pre_caption(info[2]) if info[2].strip() else ""
    recall_product_name = pre_caption(info[5]) if info[5].strip() else ""
    query_category = (
        hash_to_bucket(info[8], 43, 1000) if info[8].strip() else 0
    )
    recall_category = (
        hash_to_bucket(info[9], 43, 1000) if info[9].strip() else 0
    )
    return (
        label,
        query_product_name,
        recall_product_name,
        query_category,
        recall_category,
    )

def read_feature_csv(file_path):
    """Read a pre-computed feature CSV and build fused feature vectors.

    Required columns (0x1d separated float lists):
        query_image_feature, recall_image_feature,
        query_text_feature, recall_text_feature, label
    """
    data_list = []
    _, header, rows = read_local_manifest(file_path, minimum_columns=5)
    required_columns = (
        "query_image_feature",
        "recall_image_feature",
        "query_text_feature",
        "recall_text_feature",
        "label",
    )
    column_indexes = {name: index for index, name in enumerate(header)}
    missing_columns = [
        column for column in required_columns if column not in column_indexes
    ]
    if missing_columns:
        raise LocalDataError(
            "feature manifest is missing required columns: "
            + ", ".join(missing_columns)
        )

    for row_number, row in enumerate(rows, start=2):
        try:
            query_img_feat = F.normalize(
                torch.from_numpy(
                    np.array(
                        row[column_indexes["query_image_feature"]].split(chr(29)),
                        dtype=np.float32,
                    )
                ),
                dim=-1,
            )
            recall_img_feat = F.normalize(
                torch.from_numpy(
                    np.array(
                        row[column_indexes["recall_image_feature"]].split(chr(29)),
                        dtype=np.float32,
                    )
                ),
                dim=-1,
            )
            query_text_feat = F.normalize(
                torch.from_numpy(
                    np.array(
                        row[column_indexes["query_text_feature"]].split(chr(29)),
                        dtype=np.float32,
                    )
                ),
                dim=-1,
            )
            recall_text_feat = F.normalize(
                torch.from_numpy(
                    np.array(
                        row[column_indexes["recall_text_feature"]].split(chr(29)),
                        dtype=np.float32,
                    )
                ),
                dim=-1,
            )
            label = float(row[column_indexes["label"]])
        except (TypeError, ValueError) as exc:
            raise row_error(row_number, "feature", exc) from exc

        image_cross_score = torch.sum(
            query_img_feat * recall_img_feat,
            dim=-1,
            keepdim=True,
        )
        text_cross_score = torch.sum(
            query_text_feat * recall_text_feat,
            dim=-1,
            keepdim=True,
        )
        query_feat = torch.cat([query_img_feat, query_text_feat], dim=-1)
        recall_feat = torch.cat([recall_img_feat, recall_text_feat], dim=-1)
        merge_feature = torch.cat(
            [query_feat, recall_feat, image_cross_score, text_cross_score],
            dim=-1,
        )
        data_list.append((merge_feature, label))

    if not data_list:
        raise LocalDataError("dataset manifest has no valid feature records")
    return data_list

class PairDataset(Dataset):
    def __init__(self, list_path, crop=True, image_root=None):
        super().__init__()
        self.list_path, self.data_list = _read_pair_manifest(list_path)
        self.crop = crop
        self.image_root = image_root
        self.transform = transforms.Compose(
            [
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=(0.485, 0.456, 0.406),
                    std=(0.229, 0.224, 0.225)
                )
            ]
        )

        print(f'crop image? {self.crop}')
        print(f'total train samples: {len(self.data_list)}')

    def __getitem__(self, index):
        row_number, info = self.data_list[index]
        img1, img2 = _load_pair_images(
            info,
            self.list_path,
            self.image_root,
            self.crop,
            row_number,
        )
        (
            label,
            query_product_name,
            recall_product_name,
            query_first_category_id,
            recall_first_category_id,
        ) = _pair_metadata(info, row_number)
        return (
            self.transform(img1),
            self.transform(img2),
            label,
            query_product_name,
            recall_product_name,
            query_first_category_id,
            recall_first_category_id,
        )

    def __len__(self):
        return len(self.data_list)

class FeatureDataset(Dataset):
    def __init__(self, list_path, crop=True):
        super().__init__()
        self.list_path = list_path
        self.data_list = read_feature_csv(list_path)

        print(f'total train samples: {len(self.data_list)}')

    def __getitem__(self, index):
        return self.data_list[index]

    def __len__(self):
        return len(self.data_list)



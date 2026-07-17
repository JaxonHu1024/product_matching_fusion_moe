from pathlib import Path
import torch
import torchvision.transforms as transforms
from PIL import Image
import re
import mmh3

from utils.local_data import (
    LocalDataError,
    read_local_manifest,
    resolve_image_path,
    row_error,
)


def save_image_if_not_exists(image, image_name, dir):
    output_dir = Path(dir).expanduser().resolve()
    full_path = (output_dir / image_name).resolve()
    try:
        full_path.relative_to(output_dir)
    except ValueError as exc:
        raise ValueError("image_name must resolve inside the output directory") from exc

    full_path.parent.mkdir(parents=True, exist_ok=True)

    if not full_path.is_file():
        image.save(full_path)
    return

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

def hash_to_bucket(string, seed=42, bucket_size=10000):
    hash_value = mmh3.hash(string, seed=seed)
    hash_value = abs(hash_value)
    bucket_index = hash_value % bucket_size
    return bucket_index


def _default_transform():
    return transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=(0.485, 0.456, 0.406),
                std=(0.229, 0.224, 0.225),
            ),
        ]
    )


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


def _load_eval_images(sample, manifest_path, image_root, crop, row_number):
    try:
        query_path = resolve_image_path(
            sample[2],
            manifest_path=manifest_path,
            image_root=image_root,
        )
    except LocalDataError as exc:
        raise row_error(row_number, "query_image", exc) from exc

    try:
        recall_path = resolve_image_path(
            sample[6],
            manifest_path=manifest_path,
            image_root=image_root,
        )
    except LocalDataError as exc:
        raise row_error(row_number, "recall_image", exc) from exc

    try:
        with Image.open(query_path) as query_file:
            query_image = query_file.convert("RGB")
        with Image.open(recall_path) as recall_file:
            recall_image = recall_file.convert("RGB")
    except (OSError, ValueError) as exc:
        raise row_error(row_number, "image", exc) from exc

    if crop:
        query_image = query_image.crop(
            _parse_crop(sample[3], row_number, "query_crop")
        )
        recall_image = recall_image.crop(
            _parse_crop(sample[7], row_number, "recall_crop")
        )
    return query_image, recall_image


def _labels(sample, row_number):
    annotation = sample[8].strip().lower()
    if annotation not in LABEL_STRICT:
        raise LocalDataError(
            f"invalid dataset manifest row {row_number}, field label"
        )
    return (
        torch.tensor(LABEL_STRICT[annotation]),
        torch.tensor(LABEL_LOOSE[annotation]),
    )


def _captions(sample):
    return (
        pre_caption(sample[1]) if sample[1].strip() else "",
        pre_caption(sample[5]) if sample[5].strip() else "",
    )


def _categories(sample):
    query_category = (
        hash_to_bucket(sample[9], 43, 1000) if sample[9].strip() else 0
    )
    recall_category = (
        hash_to_bucket(sample[10], 43, 1000) if sample[10].strip() else 0
    )
    return query_category, recall_category


# Annotation string -> label under two positive-class definitions:
#   LABEL_STRICT: only "same_product" is positive
#   LABEL_LOOSE : both "same_product" and "similar" are positive
LABEL_STRICT = {
    'same_product': 1,
    'similar': 0,
    'unrelated': 0,
    'title_mismatch': 0,
}
LABEL_LOOSE = {
    'same_product': 1,
    'similar': 1,
    'unrelated': 0,
    'title_mismatch': 0,
}


class Eval_Dataset_Image(torch.utils.data.Dataset):
    def __init__(self, manifest_path, crop=False, transform=None, image_root=None):
        self.manifest_path, _, rows = read_local_manifest(
            manifest_path,
            minimum_columns=11,
        )
        self.records = list(enumerate(rows, start=2))
        self.image_root = image_root
        self.transform = transform or _default_transform()
        self.anno2label1 = LABEL_STRICT
        self.anno2label2 = LABEL_LOOSE
        self.crop = crop
        print(f'crop image? {self.crop}')
        print(f'total samples: {len(self.records)}')

    def __getitem__(self, index):
        row_number, sample = self.records[index]
        query_img, doc_img = _load_eval_images(
            sample,
            self.manifest_path,
            self.image_root,
            self.crop,
            row_number,
        )
        label1, label2 = _labels(sample, row_number)
        return (
            self.transform(query_img),
            self.transform(doc_img),
            label1,
            label2,
        )

    def __len__(self):
        return len(self.records)

class Eval_Dataset_Multimodal(torch.utils.data.Dataset):
    def __init__(self, manifest_path, crop=False, transform=None, image_root=None):
        self.manifest_path, _, rows = read_local_manifest(
            manifest_path,
            minimum_columns=11,
        )
        self.records = list(enumerate(rows, start=2))
        self.image_root = image_root
        self.transform = transform or _default_transform()
        self.anno2label1 = LABEL_STRICT
        self.anno2label2 = LABEL_LOOSE
        self.crop = crop
        print(f'crop image? {self.crop}')
        print(f'total samples: {len(self.records)}')

    def __getitem__(self, index):
        row_number, sample = self.records[index]
        query_img, doc_img = _load_eval_images(
            sample,
            self.manifest_path,
            self.image_root,
            self.crop,
            row_number,
        )
        label1, label2 = _labels(sample, row_number)
        query_product_name, recall_product_name = _captions(sample)
        query_first_category_id, recall_first_category_id = _categories(sample)
        return (
            self.transform(query_img),
            self.transform(doc_img),
            query_product_name,
            recall_product_name,
            query_first_category_id,
            recall_first_category_id,
            label1,
            label2,
        )

    def __len__(self):
        return len(self.records)

class Eval_Dataset_multimodal(torch.utils.data.Dataset):
    def __init__(self, manifest_path, crop=False, transform=None, image_root=None):
        self.manifest_path, _, rows = read_local_manifest(
            manifest_path,
            minimum_columns=11,
        )
        self.records = list(enumerate(rows, start=2))
        self.image_root = image_root
        self.transform = transform or _default_transform()
        self.anno2label = LABEL_LOOSE
        self.crop = crop
        print(f'crop image? {self.crop}')
        print(f'total samples: {len(self.records)}')

    def __getitem__(self, index):
        row_number, sample = self.records[index]
        query_img, doc_img = _load_eval_images(
            sample,
            self.manifest_path,
            self.image_root,
            self.crop,
            row_number,
        )
        _, label = _labels(sample, row_number)
        query_product_name, recall_product_name = _captions(sample)
        return (
            self.transform(query_img),
            self.transform(doc_img),
            query_product_name,
            recall_product_name,
            label,
        )

    def __len__(self):
        return len(self.records)

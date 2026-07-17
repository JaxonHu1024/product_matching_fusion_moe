"""Iterable dataset for local multi-modal (image + OCR + CPV + name) manifests.

Each CSV/TSV row is expected to provide the following columns (in order)::

    sample_id, label, query_image_path, recall_image_path,
    query_ocr_text, recall_ocr_text,
    query_sale_properties, recall_sale_properties,
    query_product_name, recall_product_name,
    query_industry_name, recall_industry_name,
    query_category_id, recall_category_id, venture

Images must be local files. Relative paths are resolved against ``image_root``
when supplied, or against the manifest directory otherwise. Rows are sharded
across distributed ranks and dataloader workers.
"""

import csv
from PIL import Image
import torch
from torch.utils.data import IterableDataset
from torchvision.transforms.functional import InterpolationMode
import torchvision.transforms as transforms
import re
import mmh3

from utils.local_data import (
    LocalDataError,
    infer_delimiter,
    resolve_image_path,
    resolve_local_file,
    row_error,
)


def _count_rows(path):
    with open(path, 'r', encoding='utf-8') as f:
        return max(sum(1 for _ in f) - 1, 0)  # minus header


class ImageIterableDataset(IterableDataset):
    def __init__(
        self,
        manifest_path,
        world_size,
        rank,
        image_root=None,
        delimiter=None,
    ):
        self.manifest_path = resolve_local_file(manifest_path, "dataset manifest")
        self.image_root = image_root
        self.delimiter = infer_delimiter(self.manifest_path, delimiter)
        self.transform = transforms.Compose(
            [
                transforms.Resize(
                    (224, 224), interpolation=InterpolationMode.BILINEAR
                ),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=(0.485, 0.456, 0.406),
                    std=(0.229, 0.224, 0.225)
                )
            ]
        )

        self.world_size = world_size
        self.rank = rank

        self.row_count = _count_rows(self.manifest_path)

        super().__init__()
        print("manifest total_row_count:{}".format(self.row_count))

    def __iter__(self):
        worker_info = torch.utils.data.get_worker_info()
        if worker_info is None:
            worker_id = 0
            num_workers = 1
        else:
            worker_id = worker_info.id
            num_workers = worker_info.num_workers
        print("worker_id:{}, num_workers:{}".format(worker_id, num_workers))

        shard_id = self.rank * num_workers + worker_id
        num_shards = self.world_size * num_workers

        data_transforms = self.transform
        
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

        def local_manifest_iterator():
            with self.manifest_path.open(
                "r",
                encoding="utf-8-sig",
                newline="",
            ) as csvfile:
                reader = csv.reader(csvfile, delimiter=self.delimiter)
                header = next(reader, None)
                if header is None or len(header) < 15:
                    raise LocalDataError(
                        "dataset manifest must include a header and fifteen columns"
                    )
                for row_idx, info in enumerate(reader):
                    row_number = row_idx + 2
                    if not info or not any(value.strip() for value in info):
                        continue
                    if row_idx % num_shards != shard_id:
                        continue
                    try:
                        if len(info) < 15:
                            raise LocalDataError(
                                f"dataset manifest row {row_number} has fewer than fifteen columns"
                            )
                        label = float(info[1])
                        image_1_path = resolve_image_path(
                            info[2],
                            manifest_path=self.manifest_path,
                            image_root=self.image_root,
                        )
                        image_2_path = resolve_image_path(
                            info[3],
                            manifest_path=self.manifest_path,
                            image_root=self.image_root,
                        )
                        with Image.open(image_1_path) as image_1:
                            img1 = image_1.convert("RGB")
                        with Image.open(image_2_path) as image_2:
                            img2 = image_2.convert("RGB")
                        img1 = data_transforms(img1)
                        img2 = data_transforms(img2)

                        query_ocr_text = pre_caption(info[4]) if info[4].strip() else ""
                        recall_ocr_text = pre_caption(info[5]) if info[5].strip() else ""

                        query_cpv, recall_cpv =  info[6], info[7]
                        query_cpv = pre_caption(query_cpv) if query_cpv.strip() else ""
                        recall_cpv = pre_caption(recall_cpv) if recall_cpv.strip() else ""

                        query_product_name = pre_caption(info[8]) if info[8].strip() else ""
                        recall_product_name = pre_caption(info[9]) if info[9].strip() else ""

                        query_industry_name, recall_industry_name = info[10], info[11]
                        query_industry_name = (
                            pre_caption(query_industry_name)
                            if query_industry_name.strip()
                            else ""
                        )
                        recall_industry_name = (
                            pre_caption(recall_industry_name)
                            if recall_industry_name.strip()
                            else ""
                        )

                        query_industry_id, recall_industry_id = info[10], info[11]
                        if query_industry_id.strip():
                            query_industry_id = hash_to_bucket(query_industry_id, 42, 10)
                        else:
                            query_industry_id = 0

                        if recall_industry_id.strip():
                            recall_industry_id = hash_to_bucket(recall_industry_id, 42, 10)
                        else:
                            recall_industry_id = 0


                        query_first_category_id, recall_first_category_id = info[12], info[13]
                        if query_first_category_id.strip():
                            query_first_category_id = hash_to_bucket(query_first_category_id, 43, 1000)
                        else:
                            query_first_category_id = 0

                        if recall_first_category_id.strip():
                            recall_first_category_id = hash_to_bucket(recall_first_category_id, 43, 1000)
                        else:
                            recall_first_category_id = 0


                        venture = info[14]
                        if venture.strip():
                            venture = hash_to_bucket(venture, 44, 20)
                        else:
                            venture = 0


                        sample_id = info[0]

                    except (LocalDataError, OSError, ValueError) as exc:
                        print(row_error(row_number, "record", exc))
                        continue
                    yield img1, img2, label, sample_id, query_ocr_text, recall_ocr_text, query_cpv, recall_cpv, query_product_name, recall_product_name, query_industry_id, recall_industry_id, query_first_category_id, recall_first_category_id, venture, query_industry_name, recall_industry_name

        return local_manifest_iterator()

import argparse
from pathlib import Path

import pandas as pd
import torch
from tqdm import tqdm

from dataloader.pair_dataset import PairDataset
from models.correlation_model.fusion_models import get_model


def _serialize_feature(values):
    return chr(29).join(str(value) for value in values)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Export a local pair manifest to a feature-only local CSV manifest."
    )
    parser.add_argument(
        "--input-manifest",
        required=True,
        help="local CSV/TSV pair manifest",
    )
    parser.add_argument(
        "--image-root",
        default=None,
        help="local image root for relative manifest paths; defaults to manifest directory",
    )
    parser.add_argument(
        "--crop",
        action="store_true",
        help="apply query_crop and recall_crop columns from the manifest",
    )
    parser.add_argument(
        "--model-name",
        default="ImageTitleScoreV1",
        help="fusion model name that provides extract_tf_feat",
    )
    parser.add_argument(
        "--output-csv",
        required=True,
        help="local feature-manifest output path",
    )
    parser.add_argument("--batch-size", default=512, type=int, help="batch size")
    parser.add_argument("--num-workers", default=32, type=int, help="data loader workers")
    return parser.parse_args()


def main(args):
    dataset = PairDataset(
        args.input_manifest,
        crop=args.crop,
        image_root=args.image_root,
    )
    model = get_model(args.model_name)
    model.cuda()
    model.eval()

    data_loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=args.batch_size,
        drop_last=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )
    query_image_features = []
    query_text_features = []
    recall_image_features = []
    recall_text_features = []
    labels = []

    with torch.no_grad():
        for batch in tqdm(data_loader):
            (
                image_1,
                image_2,
                label,
                query_product_name,
                recall_product_name,
                query_first_category_id,
                recall_first_category_id,
            ) = batch
            input_data = {
                "image_1": image_1.cuda(),
                "image_2": image_2.cuda(),
                "label": label.float().cuda(),
                "query_product_name": query_product_name,
                "recall_product_name": recall_product_name,
                "query_first_category_id": query_first_category_id.cuda(),
                "recall_first_category_id": recall_first_category_id.cuda(),
            }
            (
                query_image_feature,
                query_text_feature,
                recall_image_feature,
                recall_text_feature,
            ) = model.extract_tf_feat(input_data)
            query_image_features.extend(query_image_feature.detach().cpu().tolist())
            query_text_features.extend(query_text_feature.detach().cpu().tolist())
            recall_image_features.extend(recall_image_feature.detach().cpu().tolist())
            recall_text_features.extend(recall_text_feature.detach().cpu().tolist())
            labels.extend(label.tolist())

    output_path = Path(args.output_csv).expanduser()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "query_image_feature": [
                _serialize_feature(feature) for feature in query_image_features
            ],
            "recall_image_feature": [
                _serialize_feature(feature) for feature in recall_image_features
            ],
            "query_text_feature": [
                _serialize_feature(feature) for feature in query_text_features
            ],
            "recall_text_feature": [
                _serialize_feature(feature) for feature in recall_text_features
            ],
            "label": labels,
        }
    ).to_csv(output_path, index=False, encoding="utf-8")


if __name__ == "__main__":
    main(parse_args())

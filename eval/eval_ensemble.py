from models import get_model
from utils.eval_dataset import Eval_Dataset_Image
from utils.eval_utils import *
import sys
from tqdm import tqdm
import os
import random
import argparse
from torchvision.transforms import *
import numpy as np

from utils.storage import load_checkpoint


def eval(model1, model2, manifest_path, image_root, crop, batch_size, n_worker):
    print('loading eval dataset!')
    dataset = Eval_Dataset_Image(
        manifest_path,
        crop=crop,
        transform=None,
        image_root=image_root,
    )

    print('start encode!')
    total_scores1, labels1, labels2 = extract_rep_score(model1, dataset, batch_size, n_worker)
    total_scores2, labels1, labels2 = extract_convnext_score(model2, dataset, batch_size, n_worker)
    labels1 = np.array(labels1)
    labels2 = np.array(labels2)

    weight_values = np.arange(0, 1.1, 0.1)

    for i in weight_values:
        total_scores = i*total_scores1+(1-i)*total_scores2

        print('----------------------------------------')
        print(f'{i}-{1-i}')
        print('same_product_vs_other')
        cal_metric(labels1, total_scores.detach().cpu().numpy())
        print('related_vs_other')
        cal_metric(labels2, total_scores.detach().cpu().numpy())

        print('--------------------------------------')
    return


def main(args):
    checkpoint_1 = load_checkpoint(args.ckpt_1, map_location="cpu")
    checkpoint_2 = load_checkpoint(args.ckpt_2, map_location="cpu")

    model1 = get_model(args.model_1)
    model2 = get_model(args.model_2)
    print(model1.load_state_dict(checkpoint_1, strict=True))
    print(model2.load_state_dict(checkpoint_2, strict=True))

    model1.eval()
    model1.cuda()
    model2.eval()
    model2.cuda()

    eval(
        model1,
        model2,
        args.eval_manifest,
        args.image_root,
        args.crop,
        args.batch_size,
        args.num_workers,
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description="Evaluate an image-model ensemble with a local CSV/TSV pair manifest."
    )
    parser.add_argument("--model-1", required=True, help="first registered model name")
    parser.add_argument(
        "--ckpt-1",
        required=True,
        help="first local checkpoint path or pinned hf:// URI",
    )
    parser.add_argument("--model-2", required=True, help="second registered model name")
    parser.add_argument(
        "--ckpt-2",
        required=True,
        help="second local checkpoint path or pinned hf:// URI",
    )
    parser.add_argument("--eval-manifest", required=True, help="local CSV/TSV pair manifest")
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
    parser.add_argument("--batch-size", default=256, type=int, help="batch size")
    parser.add_argument("--num-workers", default=8, type=int, help="data loader workers")
    main(parser.parse_args())



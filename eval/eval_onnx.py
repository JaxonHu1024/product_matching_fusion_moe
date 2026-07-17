from models import get_model
from utils.eval_dataset import Eval_Dataset_Image
from utils.eval_utils import *
import sys
from tqdm import tqdm
import os
import random
import argparse


def eval(model, manifest_path, image_root, crop):

    print('loading eval dataset!')
    dataset = Eval_Dataset_Image(
        manifest_path,
        crop=crop,
        transform=None,
        image_root=image_root,
    )

    print('start encode!')
    total_scores, labels1, labels2 = extract_score_onnx(
        model,
        dataset,
        batch_size,
        n_worker,
    )
    print(total_scores.shape)
    labels1 = np.array(labels1)
    labels2 = np.array(labels2)
    print('same_product_vs_other')
    cal_metric(labels1, total_scores.detach().cpu().numpy())
    print('related_vs_other')
    cal_metric(labels2, total_scores.detach().cpu().numpy())
    
    print('--------------------------------------')
    return 


def main(args):
    print(f'start loading model...')
    model = get_model(args.model, ckpt_path=args.ckpt, model_type='onnx')
    print('-----------------------------------')

    eval(model, args.eval_manifest, args.image_root, args.crop)
        

if __name__ == '__main__':

    parser = argparse.ArgumentParser(
        description="Evaluate an ONNX image model with a local CSV/TSV pair manifest."
    )
    parser.add_argument("--model", required=True, type=str, help="registered model name")
    parser.add_argument("--ckpt", required=True, type=str, help="local ONNX model path")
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

    args = parser.parse_args()

    batch_size = 256
    n_worker = os.cpu_count() if os.cpu_count()<16 else 16

    print(f'use_cpu_cores: {n_worker}')
    for k,v in vars(args).items():
        print(f'{k}: {v}')

    main(args)



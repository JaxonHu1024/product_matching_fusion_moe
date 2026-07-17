from models.correlation_model.fusion_models import get_model
from utils.eval_dataset import Eval_Dataset_multimodal
from utils.eval_utils import *
import sys
from tqdm import tqdm
import os
import random
import argparse


def eval(model, manifest_path, image_root, crop):

    print('loading eval dataset!')
    dataset = Eval_Dataset_multimodal(
        manifest_path,
        crop=crop,
        transform=None,
        image_root=image_root,
    )

    print('start encode!')
    total_scores, labels = extract_multimodal_score(model, dataset, batch_size, n_worker)
    print(total_scores.shape)
    labels = np.array(labels)
    cal_metric(labels, total_scores.detach().cpu().numpy())
    
    print('--------------------------------------')
    return 


def main(args):
    print(f'start loading model...')
    model = get_model(args.model)
    model.eval()
    model.cuda()
    print('-----------------------------------')

    eval(model, args.eval_manifest, args.image_root, args.crop)
        

if __name__ == '__main__':

    parser = argparse.ArgumentParser(
        description="Evaluate a multi-modal encoder with a local CSV/TSV pair manifest."
    )
    parser.add_argument("model", type=str, help="registered model name")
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
    # batch_size = 16
    n_worker = 16

    print(f'use_cpu_cores: {n_worker}')
    for k,v in vars(args).items():
        print(f'{k}: {v}')

    main(args)



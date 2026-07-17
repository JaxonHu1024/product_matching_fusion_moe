from models.correlation_model.fusion_models import get_model
from utils.eval_dataset import Eval_Dataset_Multimodal
from dataloader.pair_dataset import FeatureDataset
from utils.eval_utils import *
import sys
from tqdm import tqdm
import os
import random
import argparse

from utils.storage import load_checkpoint


def eval(model, manifest_path, image_root, crop):

    print('loading eval dataset!')
    dataset = Eval_Dataset_Multimodal(
        manifest_path,
        crop=crop,
        transform=None,
        image_root=image_root,
    )
    print('start encode!')
    total_scores, labels1, labels2 = extract_score_mm(model, dataset, batch_size, n_worker)
    print(total_scores.shape)
    labels1 = np.array(labels1)
    labels2 = np.array(labels2)
    print('same_product_vs_other')
    v1 = cal_metric(labels1, total_scores.detach().cpu().numpy())
    print('related_vs_other')
    v2 = cal_metric(labels2, total_scores.detach().cpu().numpy())

    print('--------------------------------------')
    return v1, v2


def eval_(model, batch_size, n_worker, manifest_path, image_root=None, crop=True):

    print('loading eval dataset!')
    dataset = Eval_Dataset_Multimodal(
        manifest_path,
        crop=crop,
        transform=None,
        image_root=image_root,
    )
    print('start encode!')
    total_scores, labels1, labels2 = extract_score_mm(model, dataset, batch_size, n_worker)
    # print(total_scores.shape)
    labels1 = np.array(labels1)
    labels2 = np.array(labels2)
    print('same_product_vs_other')
    v1 = cal_metric(labels1, total_scores.detach().cpu().numpy())
    print('related_vs_other')
    v2 = cal_metric(labels2, total_scores.detach().cpu().numpy())

    print('--------------------------------------')
    return v1, v2

def eval_feat(model, batch_size, n_worker, manifest_path):
    print('loading eval dataset!')
    dataset = FeatureDataset(manifest_path)
    print('start encode!')
    total_scores, labels1, labels2 = extract_score_feat(model, dataset, batch_size, n_worker)
    # print(total_scores.shape)
    labels1 = np.array(labels1)
    labels2 = np.array(labels2)
    print('same_product_vs_other')
    v1 = cal_metric(labels1, total_scores.detach().cpu().numpy())
    print('related_vs_other')
    v2 = cal_metric(labels2, total_scores.detach().cpu().numpy())

    print('--------------------------------------')
    return v1, v2


def main(args):
    checkpoint = load_checkpoint(args.ckpt, map_location="cpu")
    print('Checkpoint loaded successfully from', args.ckpt)

    model = get_model(args.model)
    message = model.load_state_dict(checkpoint, strict=True)
    print(message)
    model.eval()
    model.cuda()

    eval(model, args.eval_manifest, args.image_root, args.crop)
        

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Evaluate a fusion model with a local CSV/TSV pair manifest.'
    )
    parser.add_argument('model', type=str, help='registered model name')
    parser.add_argument('ckpt', type=str, help='local checkpoint path or pinned hf:// URI')
    parser.add_argument('--eval-manifest', required=True, help='local CSV/TSV pair manifest')
    parser.add_argument(
        '--image-root',
        default=None,
        help='local image root for relative manifest paths; defaults to manifest directory',
    )
    parser.add_argument(
        '--crop',
        action='store_true',
        help='apply query_crop and recall_crop columns from the manifest',
    )
    
    args = parser.parse_args()

    batch_size = 256
    n_worker = os.cpu_count() if os.cpu_count()<16 else 16

    main(args)



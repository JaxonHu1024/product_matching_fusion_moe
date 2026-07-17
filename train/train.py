import argparse
from random import shuffle
import torch
import os
import sys
import logging
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler


from models.correlation_model.fusion_models import get_model

import torch.utils.data
import traceback
import torch.nn.functional as F
import torch.nn as nn
import time
import torch.distributed as dist
import multiprocessing
from torch.cuda.amp import autocast

from utils.metrics import ContinuousAUC

from torch.utils.tensorboard import SummaryWriter
from utils.storage import load_checkpoint
from utils.utils_logging import init_logging,AverageMeter
from utils.utils_callbacks import CallBackLogging
from eval.eval_moe import eval_


class FocalLoss(nn.Module):
    def __init__(self, alpha=4, gamma=2, logits=True):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.logits = logits

    def forward(self, inputs, targets):
        weights = torch.where(targets == 1, torch.ones_like(targets) * self.alpha, torch.ones_like(targets))

        if self.logits:
            BCE_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction='none')
        else:
            BCE_loss = F.binary_cross_entropy(inputs, targets, reduction='none')
        
        pt = torch.exp(-BCE_loss)
        F_loss = weights * (1 - pt) ** self.gamma * BCE_loss

        return torch.mean(F_loss)

def rank_loss(logits, labels):
    pairwise_logits = logits.unsqueeze(1) - logits.unsqueeze(0)
    pairwise_mask = (labels.unsqueeze(1) > labels.unsqueeze(0)).float()
    pairwise_logits = pairwise_logits[pairwise_mask.bool()]
    pairwise_psudo_labels = torch.ones_like(pairwise_logits)
    rank_loss_value = torch.mean(F.binary_cross_entropy_with_logits(pairwise_logits, pairwise_psudo_labels))
    if torch.isnan(rank_loss_value):
        rank_loss_value = torch.zeros_like(rank_loss_value)
    return rank_loss_value

class Train():
    def __init__(self, args):
        self.model_path = args.model_path
        self.output_name = args.output_name
        self.batch_size = args.batch_size
        self.epoch_num = args.epoch_num
        self.world_size = args.world_size
        self.crop = args.crop
        self.rank = args.rank
        self.local_rank = args.local_rank
        self.lr = args.lr
        self.save_step = args.save_step
        self.global_step = 0
        self.queue_size = args.queue_size
        self.rank_weight = args.rank_weight
        self.save_to = args.save_to
        self.model_name = args.model_name
        self.freeze = args.freeze
        self.load_from = args.load_from
        self.eval_manifest = args.eval_manifest
        self.eval_image_root = args.eval_image_root
        
        self.alpha = args.alpha
        self.gamma = args.gamma

        os.makedirs(args.save_to, exist_ok=True)
        self.summary_writer = (
            SummaryWriter(log_dir=os.path.join(self.save_to, "tensorboard"))
            if int(self.rank) == 0
            else None
        )
        self.callback_logging = CallBackLogging(frequent=args.frequent, writer=self.summary_writer)
        init_logging(self.rank, self.save_to)
        logging.info(f"use args: {args}")
        logging.info(f"world size: {self.world_size} rank: {self.rank} local rank: {self.local_rank}")
        
        print("before load model: ")
        print_cuda_memory_usage()
        model = self.load_model()
        self.model = model
        self.scaler = torch.cuda.amp.GradScaler()
        # self.save_step = args.save_step
        print("after load model: ")
        print_cuda_memory_usage()
        from dataloader.pair_dataset import PairDataset

        self.train_dataset = PairDataset(
            args.train_manifest,
            crop=args.crop,
            image_root=args.image_root,
        )
        self.train_dataloader = self.get_dataloader_local()
        self.optim = self.get_optim()
        return

    def get_dataloader(self):
        trainloader = torch.utils.data.DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            num_workers=12,
            drop_last=True,
            pin_memory=True
        )
        return trainloader

    def get_dataloader_local(self):

        train_sampler = DistributedSampler(self.train_dataset, num_replicas=self.world_size, rank=self.rank)
        train_loader = DataLoader(dataset=self.train_dataset, batch_size=self.batch_size, sampler=train_sampler, num_workers=32, pin_memory=True,drop_last=False)

        return train_loader

    def load_model(self):
        """
            Load model from pretrained model
        """
        model = get_model(self.model_name)
        if self.load_from:
            logging.info(f'load pretrain weight from {self.load_from}')
            ckpt = load_checkpoint(self.load_from, map_location="cpu")
            msg = model.load_state_dict(ckpt, strict=True)
            logging.info(msg)
        if self.freeze:
            logging.info('freeze visual_encoder and text_encoder')
            for name, param in model.named_parameters():
                if name.startswith("visual_encoder") or name.startswith("text_encoder"):
                    param.requires_grad = False
        model.cuda()
        model = nn.parallel.DistributedDataParallel(model, find_unused_parameters=True)
        model.train()
        return model

    def run(self):
        self.auc = ContinuousAUC()
        for epoch_step in range(self.epoch_num):
            self.train_dataloader.sampler.set_epoch(epoch_step)
            self.train_epoch(epoch_step)
            self.auc.reset()
        return

    def train_epoch(self, epoch_step):
        focal_loss = FocalLoss(alpha=self.alpha, gamma=self.gamma)
        step = 0
        l1 = AverageMeter()
        l2 = AverageMeter()
        l3 = AverageMeter()
        logging.info(f"start train epoch:{epoch_step}...")
        self.model.train()
        # torch.autograd.set_detect_anomaly(True)
        for _d in self.train_dataloader:
            try:
                #time_start = time.time()
                img_1, img_2, label, query_product_name, recall_product_name, query_first_category_id, recall_first_category_id = _d
                input_data = {
                    "image_1": img_1.cuda(),
                    "image_2": img_2.cuda(),
                    "label": label.float().cuda(),
                    "query_product_name": query_product_name,
                    "recall_product_name": recall_product_name,
                    "query_first_category_id": query_first_category_id.cuda(),
                    "recall_first_category_id": recall_first_category_id.cuda(),
                }

                logits, labels, scores = self.model(input_data)
                
                loss_f = focal_loss(logits, labels)
                loss_r = self.rank_weight * rank_loss(logits, labels)
                loss = loss_f + loss_r
                # loss = loss_f

                loss_item = loss.detach().cpu().item()
                loss_f_item = loss_f.detach().cpu().item()
                loss_r_item = loss_r.detach().cpu().item()

                #need change 
                self.auc.update(scores.cpu(), label.float())
                l1.update(loss_f_item, 1)
                l2.update(loss_r_item, 1)
                l3.update(loss_item, 1)
                self.callback_logging(epoch_step, step, self.global_step, l1, l2, l3, self.auc.compute(), self.get_current_lr())

                scale = self.scaler.get_scale()
                self.optim.zero_grad()
                self.scaler.scale(loss).backward()
                self.scaler.step(self.optim)
                self.scaler.update()
                self.global_step += 1
                step += 1

            except StopIteration as stop_iter_e:
                print("epoch done")
                break
            except Exception as e:
                print("Error:{}".format(traceback.format_exc()))
                traceback.print_exc()
                
        if self.rank == 0 and step != 0:
            print("model saving")
            file_path = f'{self.save_to}/{epoch_step}.pth'
            torch.save(self.model.module.state_dict(), file_path, _use_new_zipfile_serialization=True)
            print('----------------------------------------------------------------------------------------------')
            print('start evaluate!')
            with torch.no_grad():
                test_model = get_model(self.model_name)
                test_model.load_state_dict(self.model.module.state_dict(), strict=True)
                test_model.eval()
                test_model.cuda()
                if self.eval_manifest:
                    v1, v2 = eval_(
                        test_model,
                        512,
                        16,
                        self.eval_manifest,
                        image_root=self.eval_image_root,
                        crop=self.crop,
                    )
                    logging.info(f"epoch {epoch_step} same_product_vs_other:{v1}")
                    logging.info(f"epoch {epoch_step} related_vs_other:{v2}")
                del test_model
                if self.eval_manifest:
                    self.summary_writer.add_scalars('same_product_vs_other', v1, epoch_step)
                    self.summary_writer.add_scalars('related_vs_other', v2, epoch_step)
            

            
        return

    def get_optim(self):
        lr = self.lr
        
        pg = [p for p in self.model.parameters() if p.requires_grad]
        trainable_params = [name for name, param in self.model.named_parameters() if param.requires_grad]
        logging.info('trainable params:')
        logging.info(trainable_params)
        optim = torch.optim.AdamW(pg, lr=lr)
        return optim

    def get_current_lr(self):
        for param_group in self.optim.param_groups:
            return param_group['lr']


def binary_accuracy(targets, predictions):
    with torch.no_grad():
        # 
        binary_predictions = torch.round(predictions)
        # 
        correct = (binary_predictions == targets).sum().item()
        # 
        accuracy = correct / targets.size(0)
    return accuracy

def print_cuda_memory_usage():
    print(torch.cuda.get_device_name(0))
    print('Memory Usage:')
    print('Allocated:', round(torch.cuda.memory_allocated(0)/1024**3,1), 'GB')
    print('Cached:   ', round(torch.cuda.memory_reserved(0)/1024**3,1), 'GB')

def handel_args():
    parser = argparse.ArgumentParser(
        description="Train a fusion model from a local CSV/TSV pair manifest."
    )
    parser.add_argument('--batch_size', default=128, type=int, help='batch size')
    parser.add_argument('--epoch_num', default=5, type=int, help='batch size')
    parser.add_argument('--model_path', default=None, type=str, help='model_path')
    parser.add_argument('--output_name', default="pretrain_model", type=str, help='model_path')
    parser.add_argument('--save_step', default=40000, type=int, help='save step')
    parser.add_argument('--lr', default=1e-5, type=float, help='lr')
    parser.add_argument(
        '--train-manifest',
        required=True,
        help='local CSV/TSV pair manifest',
    )
    parser.add_argument(
        '--image-root',
        default=None,
        help='local image root for relative manifest paths; defaults to manifest directory',
    )
    parser.add_argument(
        '--eval-manifest',
        default=None,
        help='optional local CSV/TSV pair manifest evaluated after each epoch',
    )
    parser.add_argument(
        '--eval-image-root',
        default=None,
        help='local image root for relative evaluation manifest paths',
    )
    parser.add_argument(
        '--crop',
        action='store_true',
        help='apply query_crop and recall_crop columns from the manifest',
    )
    parser.add_argument('--queue_size', default=192000, type=int, help='lr')
    
    parser.add_argument('--alpha', default=4, type=float, help='alpha in focal loss')
    parser.add_argument('--gamma', default=2, type=float, help='gamma in focal loss')
    parser.add_argument('--rank_weight', default=0.01, type=float, help='weight of rank loss')
    parser.add_argument('--save_to', default=None, type=str, help='save checkpoint to')
    parser.add_argument('--model_name', default=None, type=str, help='model name')
    parser.add_argument('--freeze', action='store_true', default=False, help='')
    parser.add_argument('--frequent', default=200, type=int, help='log frequent')
    parser.add_argument('--load_from', default="", type=str, help='use weight from')


    
    parser.add_argument(
        "--local_rank",
        type=int,
        default=-1,
        help="Local rank passed from distributed launcher.",
    )
    args = parser.parse_args()

    return args


def main(args):
    # init dist env
    print('init pytorch ddp')
    dist.init_process_group(backend='nccl', init_method='env://')
    dist.barrier()
    args.world_size = dist.get_world_size()
    args.rank = dist.get_rank()
    args.local_rank = int(os.environ['LOCAL_RANK'])
    print("world size:", args.world_size, " rank:", args.rank, " local rank:", args.local_rank)
    train = Train(args)
    train.run()
    return


if __name__ == "__main__":
    args = handel_args()
    main(args)

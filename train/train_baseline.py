import argparse
from random import shuffle
import torch
import os
import sys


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
        self.rank = args.rank
        self.local_rank = args.local_rank
        self.lr = args.lr
        self.save_step = args.save_step
        self.global_step = 0
        self.queue_size = args.queue_size
        self.rank_weight = args.rank_weight
        self.save_to = args.save_to
        self.model_name = args.model_name
        
        self.alpha = args.alpha
        self.gamma = args.gamma
        
        print("before load model: ")
        print_cuda_memory_usage()
        model = self.load_model()
        self.model = model
        self.scaler = torch.cuda.amp.GradScaler()
        # self.save_step = args.save_step
        print(f"word size: {self.world_size}, rank: {self.rank}")
        print("before load data: ")
        print_cuda_memory_usage()
        if args.manifest_type == "image-title":
            from dataloader.image_title_dataloader import ImageIterableDataset
        else:
            from dataloader.multi_modal_dataloader import ImageIterableDataset
        self.train_dataset = ImageIterableDataset(
            args.train_manifest,
            self.world_size,
            self.rank,
            image_root=args.image_root,
        )
        self.train_dataloader = self.get_dataloader()
        self.contrastive_switch = args.contrastive_switch
        if self.contrastive_switch:
            self.is_contrastive = False
            self.contrastive_switch_step = 600
        else:
            self.is_contrastive = True
        self.optim = self.get_optim()
        print("after load data: ")
        print_cuda_memory_usage()
        return

    def get_dataloader(self):
        trainloader = torch.utils.data.DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            num_workers=8,
            drop_last=True,
        )
        return trainloader

    def load_model(self):
        """
            Load model from pretrained model
        """
        model = get_model(self.model_name)
        model.cuda()
        model = nn.parallel.DistributedDataParallel(model, find_unused_parameters=True)
        model.train()
        return model

    def run(self):
        # self.auc = ContinuousAUC()
        for epoch_step in range(self.epoch_num):
            self.train_epoch(epoch_step)
            # self.auc.reset()
        return

    def train_epoch(self, epoch_step):
        count_total = 0
        count_sucess = 0
        step = 0
        print("train...")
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
                # time_end = time.time()
                # print("batch data loader time : {}", time_end - time_start)
                
                #time_start = time.time()
                logits, labels, scores = self.model(input_data)
                
                focal_loss = FocalLoss(alpha=self.alpha, gamma=self.gamma)
                loss_f = focal_loss(logits, labels)
                # loss_r = self.rank_weight * rank_loss(logits, labels)
                loss = loss_f
                # print(self.global_step)
                # print(logits)
                # print(labels)
                # print(scores)
                # print(loss.detach().cpu().item())
                # print('---------------')
                # time_end = time.time()
                # print("model compute batch time : {}", time_end - time_start)

                #need change 
                # self.auc.update(scores.cpu(), label.float())

                loss_item = loss.detach().cpu().item()
                scale = self.scaler.get_scale()
                self.optim.zero_grad()
                self.scaler.scale(loss).backward()
                self.scaler.step(self.optim)
                self.scaler.update()
                self.global_step += 1
                
                loss_f_item = loss_f.detach().cpu().item()
                # loss_r_item = loss_r.detach().cpu().item()

                if self.local_rank == 0 and step % 200 == 0:
                    # print(
                    #     "step: {}, loss: {}, scale: {}, auc: {}, focal loss: {}, rank loss: {}".format(
                    #         step, loss_item, scale, self.auc.compute(), loss_f_item, loss_r_item
                    #     )
                    # )

                    print(
                        "step: {}, loss: {}, scale: {}, focal loss: {}".format(
                            step, loss_item, scale, loss_f_item
                        )
                    )

                step += 1
                

            except StopIteration as stop_iter_e:
                print("epoch done")
                break
            except Exception as e:
                print("Error:{}".format(traceback.format_exc()))
                traceback.print_exc()
                
        if self.rank == 0 and step != 0:
            print("model saving")
            file_path = f'{self.save_to}/{epoch_step}_{step}.pth'
            torch.save(self.model.module.state_dict(), file_path, _use_new_zipfile_serialization=True)
            
            
        return

    def get_optim(self):
        lr = self.lr
        
        pg = [p for p in self.model.parameters() if p.requires_grad]
        optim = torch.optim.AdamW(pg, lr=lr)
        return optim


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
        description="Train a baseline model from a local CSV/TSV manifest."
    )
    parser.add_argument(
        '--manifest-type',
        choices=('image-title', 'multi-modal'),
        default='image-title',
        help='local manifest schema',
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
        help='local CSV/TSV training manifest',
    )
    parser.add_argument(
        '--image-root',
        default=None,
        help='local image root for relative manifest paths; defaults to manifest directory',
    )
    parser.add_argument('--queue_size', default=192000, type=int, help='lr')
    parser.add_argument('--contrastive_switch', default=False, type=bool, help='contrastive_switch')

    parser.add_argument('--alpha', default=4, type=float, help='alpha in focal loss')
    parser.add_argument('--gamma', default=2, type=float, help='gamma in focal loss')
    parser.add_argument('--rank_weight', default=0.01, type=float, help='weight of rank loss')
    parser.add_argument('--save_to', default=None, type=str, help='save checkpoint to')
    parser.add_argument('--model_name', default=None, type=str, help='model name')


    parser.add_argument(
        "--local_rank",
        type=int,
        default=-1,
        help="Local rank passed from distributed launcher.",
    )
    args = parser.parse_args()
    return args


def main(args):
    os.makedirs(args.save_to, exist_ok=True)
    # init dist env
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
    print(args)
    main(args)

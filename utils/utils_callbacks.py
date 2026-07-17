import logging
import os
import time
from typing import List
import torch

# from eval import verification
from utils.utils_logging import AverageMeter
from torch.utils.tensorboard import SummaryWriter
from torch import distributed
from datetime import datetime

class CallBackLogging(object):
    def __init__(self, frequent=200, start_step=0,writer=None):
        self.frequent: int = frequent
        self.rank: int = distributed.get_rank()
        self.world_size: int = distributed.get_world_size()
        self.start_step: int = start_step
        self.writer = writer

        self.init = False
        print(f'init CallBackLogging for Rank: {self.rank} of {self.world_size}')

    def __call__(self,
                epoch: int,
                step_in_epoch: int,
                global_step: int,
                loss_f: AverageMeter,
                loss_r: AverageMeter,
                loss_t: AverageMeter,
                auc: float,
                learning_rate: float,
                **kwargs):
        if self.rank == 0 and global_step > 0 and global_step % self.frequent == 0:
            if self.init:
                if self.writer is not None:
                    self.writer.add_scalar('loss_focal', loss_f.avg, global_step)
                    self.writer.add_scalar('loss_rank', loss_r.avg, global_step)
                    self.writer.add_scalar('loss_total', loss_t.avg, global_step)
                    self.writer.add_scalar('auc', auc, global_step)
                    self.writer.add_scalar('learning_rate', learning_rate, global_step)
                msg = f"Epoch {epoch}-{step_in_epoch} Loss_focal: {loss_f.avg:.8f} Loss_rank: {loss_r.avg:.8f} Loss_total: {loss_t.avg:.8f}  AUC: {auc:.4f} Learning_rate: {learning_rate:.8f}"
                logging.info(msg)
                loss_f.reset()
                loss_r.reset()
                loss_t.reset()
                
            else:
                self.init = True
                

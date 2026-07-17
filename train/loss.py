import torch
import torch.nn.functional as F
import torch.nn as nn
def rank_loss(logits, labels):
    pairwise_logits = logits.unsqueeze(1) - logits.unsqueeze(0)
    pairwise_mask = (labels.unsqueeze(1) > labels.unsqueeze(0)).float()
    pairwise_logits = pairwise_logits[pairwise_mask.bool()]
    pairwise_psudo_labels = torch.ones_like(pairwise_logits)
    rank_loss_value = torch.mean(F.binary_cross_entropy_with_logits(pairwise_logits, pairwise_psudo_labels))
    if torch.isnan(rank_loss_value):
        rank_loss_value = torch.zeros_like(rank_loss_value)
    return rank_loss_value

def focal(inputs, targets, alpha=4, gamma=2, logits=True):
    weights = torch.where(targets == 1, torch.ones_like(targets) * alpha, torch.ones_like(targets))

    if logits:
        BCE_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction='none')
    else:
        BCE_loss = F.binary_cross_entropy(inputs, targets, reduction='none')
    
    pt = torch.exp(-BCE_loss)
    F_loss = weights * (1 - pt) ** gamma * BCE_loss

    return F_loss, torch.mean(F_loss)

# labels = torch.tensor([1, 0, 1, 0], dtype=torch.float64)  
# logits = torch.tensor([0.9, -0.5, 0.7, -0.8],dtype=torch.float64)
# print(focal(logits, labels))

labels = torch.tensor([1, 0, 1, 0], dtype=torch.float32)  
logits = torch.tensor([0.9, -0.5, 1.7, -0.6],dtype=torch.float32)
print(focal(logits, labels))
print('--------------------')
loss = rank_loss(logits, labels)
print(loss)
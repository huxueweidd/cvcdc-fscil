"""#3 (part 3): peak training memory for base-session training step.

Measures torch.cuda.max_memory_allocated over one real training step
(multi-crop batch + contrastive forward + backward) for cub200 baseline
and final configurations.

Usage (savc env):
    python measure_memory.py
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test import get_command_line_parser
from dataloader.data_utils import set_up_datasets, get_base_dataloader
from models.savc.Network import MYNET
from augmentations import fantasy
from losses import SupContrastive
import torch.nn.functional as F

CONFIGS = [
    ('cub200/baseline_bs96',
     ['-dataset', 'cub200', '-moco_dim', '128', '-moco_k', '8192', '-mlp', '-fantasy', 'rotation2',
      '-batch_size_base', '96']),
    ('cub200/final_bs64',
     ['-dataset', 'cub200', '-moco_dim', '128', '-moco_k', '8192', '-mlp', '-fantasy', 'rotation2',
      '-batch_size_base', '64', '-use_vit', 'True', '-fusion_dim', '512', '-patch_size', '32', '-vit_dim', '512']),
]


def one_step(model, batch, transform, args, criterion):
    data, single_labels = [_ for _ in batch]
    b, c, h, w = data[1].shape
    original = data[0].cuda(non_blocking=True)
    data[1] = data[1].cuda(non_blocking=True)
    data[2] = data[2].cuda(non_blocking=True)
    single_labels = single_labels.cuda(non_blocking=True)
    data_small = data[args.num_crops[0] + 1].unsqueeze(1)
    for j in range(1, args.num_crops[1]):
        data_small = torch.cat((data_small, data[j + args.num_crops[0] + 1].unsqueeze(1)), dim=1)
    data_small = data_small.view(-1, c, args.size_crops[1], args.size_crops[1]).cuda(non_blocking=True)

    data_classify = transform(original)
    data_query = transform(data[1])
    data_key = transform(data[2])
    data_small = transform(data_small)
    m = data_query.size()[0] // b
    joint_labels = torch.stack([single_labels * m + ii for ii in range(m)], 1).view(-1)

    joint_preds, out_g, out_s, tgt_g, tgt_s = model(
        im_cla=data_classify, im_q=data_query, im_k=data_key,
        labels=joint_labels, im_q_small=data_small)
    loss_moco = args.alpha * criterion(out_g, tgt_g) + args.beta * criterion(out_s, tgt_s)
    joint_preds = joint_preds[:, :args.base_class * m]
    joint_loss = F.cross_entropy(joint_preds, joint_labels)
    loss = joint_loss + loss_moco
    loss.backward()


def main():
    parser = get_command_line_parser()
    criterion = SupContrastive().cuda()
    rows = []
    for name, extra in CONFIGS:
        args = parser.parse_args(extra + ['-num_workers', '8'])
        args = set_up_datasets(args)
        transform, num_trans = fantasy.__dict__[args.fantasy]()
        model = MYNET(args, mode='ft_cos', trans=num_trans).cuda()

        trainset, trainloader, _ = get_base_dataloader(args)
        trainset.multi_train = True
        batch = next(iter(trainloader))

        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        one_step(model, batch, transform, args, criterion)
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated() / 1024 ** 3
        print('{}: peak training-step memory = {:.2f} GB'.format(name, peak))
        rows.append(dict(config=name, batch_size=args.batch_size_base, peak_memory_GB=round(peak, 2)))
        del model, batch
        torch.cuda.empty_cache()

    import csv
    os.makedirs('experiments_data/efficiency', exist_ok=True)
    with open('experiments_data/efficiency/memory.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['config', 'batch_size', 'peak_memory_GB'])
        w.writeheader()
        w.writerows(rows)
    print('saved: experiments_data/efficiency/memory.csv')


if __name__ == '__main__':
    main()

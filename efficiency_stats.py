"""#3 (part 1): parameter count and inference FLOPs for model variants.

Outputs:
    experiments_data/efficiency/params.csv
    experiments_data/efficiency/flops.csv
"""
import csv
import os
import sys

import torch
from thop import profile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test import get_command_line_parser
from dataloader.data_utils import set_up_datasets
from models.savc.Network import MYNET

# dataset -> (image size, config list)
CONFIGS = {
    'cub200': [
        ('baseline', ['-dataset', 'cub200', '-moco_dim', '128', '-moco_k', '8192', '-mlp', '-fantasy', 'rotation2']),
        ('final',    ['-dataset', 'cub200', '-moco_dim', '128', '-moco_k', '8192', '-mlp', '-fantasy', 'rotation2',
                      '-use_vit', 'True', '-fusion_dim', '512', '-patch_size', '32', '-vit_dim', '512']),
        ('r34_ctrl', ['-dataset', 'cub200', '-moco_dim', '128', '-moco_k', '8192', '-mlp', '-fantasy', 'rotation2',
                      '-backbone', 'resnet34']),
    ],
    'cifar100': [
        ('baseline', ['-dataset', 'cifar100', '-moco_dim', '32', '-moco_k', '8192', '-mlp', '-fantasy', 'rotation2']),
        ('final',    ['-dataset', 'cifar100', '-moco_dim', '32', '-moco_k', '8192', '-mlp', '-fantasy', 'rotation2',
                      '-use_vit', 'True', '-fusion_dim', '512', '-patch_size', '8', '-vit_dim', '64']),
    ],
    'mini_imagenet': [
        ('baseline', ['-dataset', 'mini_imagenet', '-moco_dim', '128', '-moco_k', '8192', '-mlp',
                      '-fantasy', 'rot_color_perm12']),
        ('final',    ['-dataset', 'mini_imagenet', '-moco_dim', '128', '-moco_k', '8192', '-mlp',
                      '-fantasy', 'rot_color_perm12', '-use_vit', 'True', '-fusion_dim', '512',
                      '-patch_size', '21', '-vit_dim', '512']),
    ],
}

IMG_SIZE = {'cub200': 224, 'cifar100': 32, 'mini_imagenet': 84}


def main():
    parser = get_command_line_parser()
    param_rows, flop_rows = [], []

    for dataset, cfgs in CONFIGS.items():
        size = IMG_SIZE[dataset]
        for name, extra in cfgs:
            args = parser.parse_args(extra)
            args = set_up_datasets(args)
            from augmentations import fantasy
            _, trans = fantasy.__dict__[args.fantasy]()
            model = MYNET(args, mode='avg_cos', trans=trans)

            def count(m):
                return sum(p.numel() for p in m.parameters())

            total = count(model)
            enc_q = count(model.encoder_q)
            vit = sum(p.numel() for p in model.encoder_q.vit.parameters()) \
                if hasattr(model.encoder_q, 'vit') else 0
            classifier = count(model.fc)

            # inference FLOPs (single image, cosine-classifier forward path)
            model = model.eval().cpu()
            x = torch.randn(1, 3, size, size)
            macs, params = profile(model, inputs=(x,), verbose=False)

            param_rows.append(dict(dataset=dataset, variant=name,
                                   params_total_M=round(total / 1e6, 2),
                                   params_encoder_q_M=round(enc_q / 1e6, 2),
                                   params_vit_branch_M=round(vit / 1e6, 2),
                                   params_classifier_M=round(classifier / 1e6, 2)))
            flop_rows.append(dict(dataset=dataset, variant=name, image_size=size,
                                  flops_M=round(macs / 1e6, 1)))
            print('{}/{}: {:.2f}M params | inference {:.1f} MFLOPs'.format(
                dataset, name, total / 1e6, macs / 1e6))

    out_dir = 'experiments_data/efficiency'
    os.makedirs(out_dir, exist_ok=True)
    with open('{}/params.csv'.format(out_dir), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(param_rows[0].keys()))
        w.writeheader()
        w.writerows(param_rows)
    with open('{}/flops.csv'.format(out_dir), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(flop_rows[0].keys()))
        w.writeheader()
        w.writerows(flop_rows)
    print('saved: {}/params.csv, {}/flops.csv'.format(out_dir, out_dir))


if __name__ == '__main__':
    main()

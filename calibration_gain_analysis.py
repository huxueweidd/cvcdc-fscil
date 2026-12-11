"""#2: Calibration gain vs semantic similarity analysis (reviewer Comment 5).

For each incremental class: quantify (a) how similar its (uncalibrated) prototype
is to the most similar base-class prototype, and (b) how much accuracy the class
gains from dynamic prototype calibration, using the controlled checkpoint pair
(no-calibration vs calibration variants, identical otherwise).

Usage (savc env, needs torch):
    python calibration_gain_analysis.py -project cvcdc -dataset cub200 \
        -gpu 0 -moco_dim 128 -moco_k 8192 -temperature 16 -mlp \
        -fantasy rotation2 -use_vit True -fusion_dim 512 -patch_size 32 -vit_dim 512 \
        [-no_calib_method hff_cvc] [-calib_method final]

Per-dataset default pairs:
    cub200:        (hff_cvc, final)
    cifar100:      (hff_cvc, final)
    mini_imagenet: (hff, final)   # miniIN's hff_cvc was trained w/o multiview; hff is the clean pair

Outputs: experiments_data/calibration_analysis/{dataset}/calibration_gain.csv
"""
import argparse
import csv
import os
import sys

import numpy as np
import torch
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from test import get_command_line_parser
from dataloader.data_utils import set_up_datasets, get_new_dataloader
from models.savc.Network import MYNET
from augmentations import fantasy

DEFAULT_PAIRS = {
    'cub200': ('hff_cvc', 'final'),
    'cifar100': ('hff_cvc', 'final'),
    'mini_imagenet': ('hff', 'final'),
}


def per_class_acc(model, testloader, transform, args, session):
    """Count-based per-class accuracy for the classes introduced at `session`."""
    test_class = args.base_class + session * args.way
    lo = test_class - args.way
    correct = {}
    total = {}
    model = model.eval()
    with torch.no_grad():
        for batch in tqdm(testloader, desc='sess {}'.format(session), leave=False):
            data, test_label = [_.cuda() for _ in batch]
            b = data.size()[0]
            data = transform(data)
            m = data.size()[0] // b
            joint_preds = model(data)[:, :test_class * m]
            agg_preds = 0
            for j in range(m):
                agg_preds = agg_preds + joint_preds[j::m, j::m] / m
            pred = agg_preds.argmax(1)
            for c in range(lo, test_class):
                mask = test_label == c
                if mask.any():
                    correct[c] = correct.get(c, 0) + (pred[mask] == c).sum().item()
                    total[c] = total.get(c, 0) + int(mask.sum().item())
    return {c: correct[c] / total[c] for c in total}


def class_prototype(fc_weight, c, trans):
    """Mean of the `trans` rows of class c in fc.weight, L2-normalized."""
    p = fc_weight[c * trans:(c + 1) * trans].mean(0)
    p = p / (p.norm() + 1e-8)
    return p


def main():
    parser = get_command_line_parser()
    parser.add_argument('-no_calib_method', type=str, default=None)
    parser.add_argument('-calib_method', type=str, default=None)
    args = parser.parse_args()

    pair = DEFAULT_PAIRS.get(args.dataset)
    if args.no_calib_method is None:
        args.no_calib_method = pair[0]
    if args.calib_method is None:
        args.calib_method = pair[1]
    args = set_up_datasets(args)

    transform, num_trans = fantasy.__dict__[args.fantasy]()
    model = MYNET(args, mode=args.base_mode, trans=num_trans).cuda()

    sessions = args.sessions  # set by set_up_datasets
    base_classes = list(range(args.base_class))

    rows = []
    for session in range(1, sessions):
        _, _, testloader = get_new_dataloader(args, session)
        lo = args.base_class + args.way * (session - 1)
        hi = args.base_class + args.way * session

        # ---- evaluate no-calibration model, extract its prototypes ----
        ckpt = torch.load('save_checkpoints/{}/{}/session{}_max_acc.pth'.format(
            args.no_calib_method, args.dataset, session))['params']
        model.load_state_dict(ckpt)
        acc_no = per_class_acc(model, testloader, transform, args, session)
        fc = model.fc.weight.data.detach().cpu()
        base_protos = {b: class_prototype(fc, b, num_trans) for b in base_classes}

        # ---- evaluate calibration model ----
        ckpt = torch.load('save_checkpoints/{}/{}/session{}_max_acc.pth'.format(
            args.calib_method, args.dataset, session))['params']
        model.load_state_dict(ckpt)
        acc_yes = per_class_acc(model, testloader, transform, args, session)

        for c in range(lo, hi):
            proto = class_prototype(fc, c, num_trans)  # uncalibrated prototype
            sim = max(float((proto * base_protos[b]).sum()) for b in base_classes)
            a_no = acc_no.get(c, float('nan'))
            a_yes = acc_yes.get(c, float('nan'))
            rows.append(dict(dataset=args.dataset, session=session, class_id=c,
                             sim=sim, acc_no=a_no, acc_yes=a_yes,
                             gain=a_yes - a_no))

    out_dir = 'experiments_data/calibration_analysis/{}'.format(args.dataset)
    os.makedirs(out_dir, exist_ok=True)
    out_csv = '{}/calibration_gain.csv'.format(out_dir)
    with open(out_csv, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['dataset', 'session', 'class_id', 'sim',
                                          'acc_no', 'acc_yes', 'gain'])
        w.writeheader()
        w.writerows(rows)
    print('saved:', out_csv)

    # ---- summary ----
    sims = np.array([r['sim'] for r in rows])
    gains = np.array([r['gain'] for r in rows])
    valid = ~np.isnan(gains)
    mean_sim = sims[valid].mean()
    mean_gain = gains[valid].mean()
    # Pearson r (manual, no scipy dependency)
    s, g = sims[valid], gains[valid]
    r = float(((s - s.mean()) * (g - g.mean())).sum() /
              (np.sqrt(((s - s.mean()) ** 2).sum() * ((g - g.mean()) ** 2).sum()) + 1e-8))
    print('classes: {} | mean sim={:.4f} | mean gain={:+.4f} | Pearson r={:+.3f}'.format(
        int(valid.sum()), mean_sim, mean_gain, r))
    print('> run `python plot_calibration_gain.py -dataset {}` (pina env) for the scatter plot'.format(args.dataset))


if __name__ == '__main__':
    main()

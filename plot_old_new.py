"""Plot old/new-class accuracy curves for ablation variants and build the
"gain fingerprint" table (dOld / dNew vs baseline) used to answer the
reviewer's novelty concern (Comment 1).

Usage:
    python plot_old_new.py -dataset cub200

Reads:  save_checkpoints/{method}/{dataset}/old_new_metrics.json
Writes: figures/old_new_curves_{dataset}.png/.pdf
        figures/old_new_fingerprint_{dataset}.md  (+ .csv)
"""
import argparse
import csv
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# method dir name -> (legend label, color, linestyle, linewidth)
METHODS = [
    ('baseline', 'Baseline (SAVC)', '#7f7f7f', '--', 1.4),
    ('hff',      '+HFF',            '#ff7f0e', '-',  1.4),
    ('cvc',      '+CVC',            '#2ca02c', '-',  1.4),
    ('soft',     '+Soft',           '#9467bd', '-',  1.4),
    ('hff_cvc',  '+HFF & CVC',      '#8c564b', '-.', 1.6),
    ('final',    'Ours (Final)',    '#1f3a93', '-',  2.6),
]


def load_metrics(method, dataset):
    path = 'experiments_data/old_new_breakdown/{}/old_new_metrics_{}.json'.format(dataset, method)
    if not os.path.exists(path):
        raise FileNotFoundError('missing: {} (run test.py -method {} first)'.format(path, method))
    with open(path) as f:
        return json.load(f)


def pct(x):
    return None if x is None else x * 100.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('-dataset', type=str, default='cub200',
                        choices=['cub200', 'cifar100', 'mini_imagenet'])
    args = parser.parse_args()
    dataset = args.dataset

    data = {m: load_metrics(m, dataset) for m, *_ in METHODS}

    # ---------------- figure ----------------
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

    for method, label, color, ls, lw in METHODS:
        metrics = data[method]
        sessions = [r['session'] for r in metrics]
        old_acc = [pct(r['acc_old']) for r in metrics]
        # new curves skip session 0 (no new classes yet)
        new_sessions = [r['session'] for r in metrics if r['acc_new_cum'] is not None]
        new_cum = [pct(r['acc_new_cum']) for r in metrics if r['acc_new_cum'] is not None]

        axes[0].plot(new_sessions, new_cum, ls, color=color, lw=lw,
                     marker='o', ms=3.5, label=label)
        axes[1].plot(sessions, old_acc, ls, color=color, lw=lw,
                     marker='o', ms=3.5, label=label)

    axes[0].set_xlabel('Session')
    axes[0].set_ylabel('New-class Acc. (%, cumulative)')
    axes[0].set_title('(a) Plasticity: new-class accuracy')
    axes[1].set_xlabel('Session')
    axes[1].set_ylabel('Old-class Acc. (%)')
    axes[1].set_title('(b) Stability: old-class accuracy')
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()

    out_dir = 'experiments_data/old_new_breakdown/{}'.format(dataset)
    os.makedirs(out_dir, exist_ok=True)
    fig.savefig('{}/old_new_curves_{}.png'.format(out_dir, dataset), dpi=300)
    fig.savefig('{}/old_new_curves_{}.pdf'.format(out_dir, dataset))
    print('figure saved to {}/old_new_curves_{}.png/.pdf'.format(out_dir, dataset))

    # ---------------- fingerprint table (last session) ----------------
    base = data['baseline'][-1]
    rows = []
    for method, label, *_ in METHODS:
        last = data[method][-1]
        d_old = None if method == 'baseline' else pct(last['acc_old']) - pct(base['acc_old'])
        d_new = None if method == 'baseline' else pct(last['acc_new_cum']) - pct(base['acc_new_cum'])
        rows.append({
            'variant': label,
            'old_acc': pct(last['acc_old']),
            'new_acc': pct(last['acc_new_cum']),
            'd_old': d_old,
            'd_new': d_new,
            'hm': pct(last['hm']),
            'conf_n2b': pct(last['conf_new2base']),
            'overall': pct(last['acc']),
        })

    lines = []
    header = '| Variant | Old Acc | New Acc (cum) | dOld | dNew | H | New->Base Conf. | Overall |'
    lines.append(header)
    lines.append('|---|---|---|---|---|---|---|---|')
    for r in rows:
        lines.append('| {} | {:.2f} | {:.2f} | {} | {} | {:.2f} | {:.2f} | {:.2f} |'.format(
            r['variant'], r['old_acc'], r['new_acc'],
            '-' if r['d_old'] is None else '{:+.2f}'.format(r['d_old']),
            '-' if r['d_new'] is None else '{:+.2f}'.format(r['d_new']),
            r['hm'], r['conf_n2b'], r['overall']))
    table_md = '\n'.join(lines)
    print('\nGain fingerprint table (last session, %):\n')
    print(table_md)

    with open('{}/old_new_fingerprint_{}.md'.format(out_dir, dataset), 'w') as fp:
        fp.write(table_md + '\n')
    with open('{}/old_new_fingerprint_{}.csv'.format(out_dir, dataset), 'w', newline='') as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print('\ntable saved to {}/old_new_fingerprint_{}.md/.csv'.format(out_dir, dataset))


if __name__ == '__main__':
    main()

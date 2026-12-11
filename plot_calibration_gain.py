"""Scatter plot for calibration gain vs semantic similarity (reads the CSV
produced by calibration_gain_analysis.py). Run in an env with matplotlib
(e.g. `pina`).

Usage:
    python plot_calibration_gain.py -dataset cub200
"""
import argparse
import csv
import os

import numpy as np

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('-dataset', type=str, default='cub200')
    args = parser.parse_args()

    csv_path = 'experiments_data/calibration_analysis/{}/calibration_gain.csv'.format(args.dataset)
    if not os.path.exists(csv_path):
        raise FileNotFoundError('missing: {} (run calibration_gain_analysis.py first)'.format(csv_path))

    rows = []
    with open(csv_path) as f:
        for r in csv.DictReader(f):
            rows.append(r)
    sims = np.array([float(r['sim']) for r in rows])
    gains = np.array([float(r['gain']) for r in rows])
    valid = ~np.isnan(gains)
    s, g = sims[valid], gains[valid]

    r = float(((s - s.mean()) * (g - g.mean())).sum() /
              (np.sqrt(((s - s.mean()) ** 2).sum() * ((g - g.mean()) ** 2).sum()) + 1e-8))

    fig, ax = plt.subplots(figsize=(6.5, 4.6))
    ax.scatter(sims, gains, s=18, alpha=0.65, color='#1f3a93', edgecolors='white', linewidths=0.4)
    if len(s) > 2:
        k = np.polyfit(s, g, 1)
        xs = np.linspace(s.min(), s.max(), 50)
        ax.plot(xs, np.polyval(k, xs), '--', color='#c0392b', lw=1.4)
    ax.axhline(0, color='gray', lw=0.8, alpha=0.6)
    ax.set_xlabel('Max cosine similarity to base-class prototypes (uncalibrated)')
    ax.set_ylabel('Accuracy gain from calibration (pp)')
    ax.set_title('{}: calibration gain vs semantic similarity\nPearson r = {:+.3f} ({} classes)'.format(
        args.dataset, r, int(valid.sum())))
    ax.grid(alpha=0.3)
    fig.tight_layout()

    out_dir = 'experiments_data/calibration_analysis/{}'.format(args.dataset)
    os.makedirs(out_dir, exist_ok=True)
    fig.savefig('{}/calibration_gain_scatter.png'.format(out_dir), dpi=300)
    print('saved: {}/calibration_gain_scatter.png'.format(out_dir))
    print('Pearson r = {:+.3f}'.format(r))


if __name__ == '__main__':
    main()

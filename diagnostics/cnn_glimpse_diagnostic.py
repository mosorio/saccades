"""Diagnose whether the frozen ventral CNN's per-glimpse representation degrades at OOD-N.

Compares, glimpse-by-glimpse, two things the CNN produces on real curriculum-task crops:
  - `out` (fc3): the 8-way shape classification layer, which DOES have a ground-truth target
    (`symbolic_shape`, the same -log-distance evidence vector ventral.py trains against).
  - `fc2`: the 25-dim penultimate layer that the RNN actually consumes (`--pass_penult`). This
    layer has no direct supervised target -- the network only shapes it indirectly, through
    whatever helps `out` classify correctly. Its distributional statistics (norm, per-dim
    mean/std) are the best available proxy for "does this representation drift in a way the
    downstream RNN -- which only ever saw fc2 vectors from in-range-N training crops -- wasn't
    prepared for", separate from whether classification accuracy itself holds up.

Run once on a dataset of in-range-N glimpses and once on a dataset of OOD-N glimpses (same CNN
checkpoint both times), then compare the two printed summaries directly.

Usage:
  python3 diagnostics/cnn_glimpse_diagnostic.py \
    --ventral=ventral_models/<checkpoint>.pt \
    --dataset=datasets/image_sets_curriculum/<inrange_split>.nc \
    --label=inrange
  python3 diagnostics/cnn_glimpse_diagnostic.py \
    --ventral=ventral_models/<checkpoint>.pt \
    --dataset=datasets/image_sets_curriculum/<oodn_split>.nc \
    --label=ood_n
"""
import argparse
import os
import sys

# Needed so `torch.load` can resolve `ventral_models.ConvNet` (the repo root, not this script's own
# diagnostics/ directory, is where that module lives) regardless of the invocation's working directory.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
import xarray as xr

TRAIN_SHAPES = [1, 2, 3, 4, 5, 6, 7, 8]  # B,C,D,E,F,G,H,J -- matches every run in this project


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--ventral', type=str, required=True, help='Path to the ventral CNN checkpoint (.pt)')
    p.add_argument('--dataset', type=str, required=True, help='Path to a curriculum .nc dataset file')
    p.add_argument('--label', type=str, default='', help='Just a tag printed in the summary, e.g. inrange / ood_n')
    p.add_argument('--n_samples', type=int, default=5000, help='Max glimpses to evaluate (subsampled for speed)')
    p.add_argument('--batch_size', type=int, default=1024)
    p.add_argument('--seed', type=int, default=0)
    args = p.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    print(f'Loading ventral checkpoint: {args.ventral}')
    model = torch.load(args.ventral, map_location='cpu', weights_only=False)
    model.eval()

    print(f'Loading dataset: {args.dataset}')
    ds = xr.open_dataset(args.dataset)
    pixels = np.asarray(ds['logpolar_pixels'].values)       # (n_examples, n_glimpses, H, W)
    target = np.asarray(ds['symbolic_shape'].values)         # (n_examples, n_glimpses, 25)
    ds.close()

    n_examples, n_glimpses, height, width = pixels.shape
    pixels = pixels.reshape(n_examples * n_glimpses, height, width)
    target = target.reshape(n_examples * n_glimpses, -1)
    target = target[:, TRAIN_SHAPES]  # same slice ventral.py applies under --multiclass

    n_total = pixels.shape[0]
    n_sample = min(args.n_samples, n_total)
    idx = np.random.choice(n_total, size=n_sample, replace=False)
    pixels = pixels[idx]
    target = target[idx]
    print(f'Evaluating {n_sample} glimpses (of {n_total} available)')

    outs, fc2s = [], []
    with torch.no_grad():
        for start in range(0, n_sample, args.batch_size):
            batch = torch.tensor(pixels[start:start + args.batch_size]).float().unsqueeze(1)  # (B, 1, H, W)
            out, fc2 = model(batch)
            outs.append(out.numpy())
            fc2s.append(fc2.numpy())
    out = np.concatenate(outs, axis=0)
    fc2 = np.concatenate(fc2s, axis=0)

    # --- Part A: classification fidelity against ground truth (the `out` layer) ---
    pred_class = out.argmax(axis=1)
    true_class = target.argmax(axis=1)
    argmax_acc = float((pred_class == true_class).mean())

    out_norm = out / (np.linalg.norm(out, axis=1, keepdims=True) + 1e-8)
    target_norm = target / (np.linalg.norm(target, axis=1, keepdims=True) + 1e-8)
    cos_sim = (out_norm * target_norm).sum(axis=1)

    # --- Part B: distributional statistics of fc2, the layer actually passed to the RNN ---
    fc2_norm_per_glimpse = np.linalg.norm(fc2, axis=1)
    fc2_dim_mean = fc2.mean(axis=0)
    fc2_dim_std = fc2.std(axis=0)

    print()
    print(f'=== Summary [{args.label}] ===')
    print(f'n_glimpses evaluated: {n_sample}')
    print()
    print('-- Part A: classification fidelity vs. symbolic ground truth (out / fc3 layer) --')
    print(f'argmax accuracy (out vs symbolic_shape):        {argmax_acc:.4f}')
    print(f'cosine similarity (out vs symbolic_shape):      mean={cos_sim.mean():.4f}  std={cos_sim.std():.4f}  '
          f'p10={np.percentile(cos_sim, 10):.4f}')
    print()
    print('-- Part B: fc2 (penultimate layer actually passed to the RNN) distribution --')
    print(f'fc2 activation norm per glimpse:                mean={fc2_norm_per_glimpse.mean():.4f}  '
          f'std={fc2_norm_per_glimpse.std():.4f}')
    print(f'fc2 per-dim mean (avg across 25 dims):           {fc2_dim_mean.mean():.4f}')
    print(f'fc2 per-dim std  (avg across 25 dims):            {fc2_dim_std.mean():.4f}')
    print(f'fc2 per-dim mean (min/max across 25 dims):       {fc2_dim_mean.min():.4f} / {fc2_dim_mean.max():.4f}')
    print(f'fc2 per-dim std  (min/max across 25 dims):       {fc2_dim_std.min():.4f} / {fc2_dim_std.max():.4f}')
    print()
    print('Save these numbers and re-run with --dataset pointing at the OTHER N condition, then '
          'compare the two summaries directly:')
    print('  - If Part A accuracy holds up at OOD-N but Part B fc2 norm/mean/std shift noticeably, '
          'the CNN still classifies glimpses fine, but the RNN is facing an actual fc2 input-'
          'distribution shift it never trained on -- points at the RNN side, not the CNN.')
    print('  - If Part A accuracy itself drops substantially at OOD-N, the CNN\'s own per-glimpse '
          'classification degrades on denser/OOD scenes -- points at the CNN side (crowding, or '
          'genuinely needing more/different training exposure).')


if __name__ == '__main__':
    main()

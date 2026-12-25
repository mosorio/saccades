#!/usr/bin/env bash
set -euo pipefail

# Small test set for curriculum-mode dataset generation.
# Generates a train split plus the four curriculum test conditions:
#   ood_combo_inrange_n  : heldout shape-combos x N values seen during training
#   ood_combo_ood_n      : heldout shape-combos x N values NOT seen during training
#   seen_combo_ood_n     : trained shape-combos  x N values NOT seen during training
#   seen_combo_inrange_n : trained shape-combos  x N values seen during training ("validation" --
#                          a fresh held-out sample from the same distribution as training)
#
# Default train/test sizes (30000/5000).

curriculum="${1:-2to7}"   # curriculum preset: 2to7, 246, 357
task="${2:-count_total}"       # task_type: count_total, count_per_shape, min, max
train_size="${3:-30000}" # examples in the train split
test_size="${4:-5000}"   # examples in each of the 4 test-condition splits
seed="${5:-42}"          # shared seed so train/test calls resolve the same combo split
what_symbolic_radius="${6:-0.665}"  # "what" evidence radius -- 0.665 matches the small model's
                                     # radius expressed as a fraction of slot spacing (~4.15
                                     # slot-widths on a grid=6 scene), vs. the legacy ~0.22
                                     # (~1.4 slot-widths) derived accidentally from noise_level.
                                     # Pass empty string "" to fall back to the legacy formula.
logscale="${7:-1}"        # 1 to pass --logscale (log-weighted falloff within the radius,
                           # matching the small model's kernel="log"), 0 for linear falloff.
noise_level="${8:-0}"      # glimpse-position jitter std = 0.1*noise_level (e.g. ~0.074 at the
                            # old default 0.74 -- ~46% of a slot-width on a grid=6 scene).
                            # Default 0 matches the small model's where_xy_noise_std=0.0 (exact,
                            # noiseless gaze coordinates); with wide --what_symbolic_radius, the
                            # model leans on precise "where" to bind evidence to the right slot,
                            # so this jitter became a real bottleneck once the radius widened.
revisit_with_replacement="${9:-1}"  # 1 to pass --revisit_with_replacement: after the guaranteed
                                     # first-pass glimpse at every object, sample remaining glimpses
                                     # i.i.d. with replacement (matches the small model's
                                     # sample_loc_sequence_cover_all_occupied). 0 (default) keeps the
                                     # legacy tiled-repeat-then-truncate behavior.
symbolic_target_format="${10:-flat}"  # flat (default, legacy) or multifield (25-field log-polar
                                       # evidence code per glimpse, see dataset_generator.py).
coverage="${11:-full}"        # full (default, legacy) or partial (exclude up to coverage_f_max
                               # fraction of a scene's objects from ever being fixated, only if an
                               # ideal observer could still recover them -- see dataset_generator.py).
coverage_f_max="${12:-0.5}"   # only used when coverage=partial.
coverage_tol="${13:-0.2}"     # only used when coverage=partial.
timesteps="${14:-fixed}"      # fixed (default, legacy) or variable (per-scene T drawn from the
                               # realistic-regime rho formula, padded to n_glimpses by repeating
                               # the last real glimpse -- see dataset_generator.py).
timesteps_rho_min="${15:-1.0}"  # only used when timesteps=variable.
coverage_resamples="${16:-1}"   # only used when coverage=partial. n_sets: how many independently
                                 # drawn recoverable exclusion sets to precompute per scene
                                 # (matching the reference's own pool size, e.g. 3). Glimpse order
                                 # and --timesteps=variable length are NOT precomputed at all --
                                 # loaders.py's CoveragePoolTensorDataset draws those fresh on
                                 # every single access (every epoch).
grid_geometry="${17:-linspace}"  # linspace (default) or pixel_block (tighter edge margin, wider
                                  # spacing, transposed row/col order -- see dataset_generator.py).
where_xy_granularity="${18:-8}"  # only used when grid_geometry=pixel_block.

echo "curriculum=$curriculum"
echo "task=$task"
echo "train_size=$train_size"
echo "test_size=$test_size"
echo "seed=$seed"
echo "what_symbolic_radius=$what_symbolic_radius"
echo "logscale=$logscale"
echo "noise_level=$noise_level"
echo "revisit_with_replacement=$revisit_with_replacement"
echo "symbolic_target_format=$symbolic_target_format"
echo "coverage=$coverage"
echo "coverage_f_max=$coverage_f_max"
echo "coverage_tol=$coverage_tol"
echo "timesteps=$timesteps"
echo "timesteps_rho_min=$timesteps_rho_min"
echo "coverage_resamples=$coverage_resamples"
echo "grid_geometry=$grid_geometry"
echo "where_xy_granularity=$where_xy_granularity"

radius_flag=""
if [ -n "$what_symbolic_radius" ]; then
  radius_flag="--what_symbolic_radius=$what_symbolic_radius"
fi
logscale_flag=""
if [ "$logscale" = "1" ]; then
  logscale_flag="--logscale"
fi
revisit_flag=""
if [ "$revisit_with_replacement" = "1" ]; then
  revisit_flag="--revisit_with_replacement"
fi
target_format_flag="--symbolic_target_format=$symbolic_target_format"
coverage_flag="--coverage=$coverage"
coverage_f_max_flag="--coverage_f_max=$coverage_f_max"
coverage_tol_flag="--coverage_tol=$coverage_tol"
timesteps_flag="--timesteps=$timesteps"
timesteps_rho_min_flag="--timesteps_rho_min=$timesteps_rho_min"
coverage_resamples_flag="--coverage_resamples=$coverage_resamples"
grid_geometry_flag=""
if [ "$grid_geometry" = "pixel_block" ]; then
  grid_geometry_flag="--grid_geometry=pixel_block --where_xy_granularity=$where_xy_granularity"
fi

# Train split
python3 datasets/dataset_generator.py --curriculum=$curriculum --dataset_split=train --task_type=$task --shapes BCDEFGHJ --train_n_total_values 3 4 5 6 7 8 9 --test_n_total_values 3 4 5 6 7 8 9 10 11 12 13 14 15 16 --curriculum_train_ratio=0.5 --seed=$seed --curriculum_seed=$seed --size=$train_size --noise_level=$noise_level --solarize --n_shapes=25 --grid=6 --n_glimpses=22 --polar --scaling=log --luminances 0.1 0.4 0.7 $radius_flag $logscale_flag $revisit_flag $target_format_flag $coverage_flag $coverage_f_max_flag $coverage_tol_flag $timesteps_flag $timesteps_rho_min_flag $coverage_resamples_flag $grid_geometry_flag

# Test: trained combos x in-range N ("validation")
python3 datasets/dataset_generator.py --curriculum=$curriculum --dataset_split=test --test_condition=seen_combo_inrange_n --task_type=$task --shapes BCDEFGHJ --train_n_total_values 3 4 5 6 7 8 9 --test_n_total_values 3 4 5 6 7 8 9 10 11 12 13 14 15 16 --curriculum_train_ratio=0.5 --seed=$seed --curriculum_seed=$seed --size=$test_size --noise_level=$noise_level --solarize --n_shapes=25 --grid=6 --n_glimpses=22 --polar --scaling=log --luminances 0.1 0.4 0.7 $radius_flag $logscale_flag $revisit_flag $target_format_flag $coverage_flag $coverage_f_max_flag $coverage_tol_flag $timesteps_flag $timesteps_rho_min_flag $coverage_resamples_flag $grid_geometry_flag

# Test: heldout combos x in-range N
python3 datasets/dataset_generator.py --curriculum=$curriculum --dataset_split=test --test_condition=ood_combo_inrange_n --task_type=$task --shapes BCDEFGHJ --train_n_total_values 3 4 5 6 7 8 9 --test_n_total_values 3 4 5 6 7 8 9 10 11 12 13 14 15 16 --curriculum_train_ratio=0.5 --seed=$seed --curriculum_seed=$seed --size=$test_size --noise_level=$noise_level --solarize --n_shapes=25 --grid=6 --n_glimpses=22 --polar --scaling=log --luminances 0.1 0.4 0.7 $radius_flag $logscale_flag $revisit_flag $target_format_flag $coverage_flag $coverage_f_max_flag $coverage_tol_flag $timesteps_flag $timesteps_rho_min_flag $coverage_resamples_flag $grid_geometry_flag

# Test: heldout combos x OOD N
python3 datasets/dataset_generator.py --curriculum=$curriculum --dataset_split=test --test_condition=ood_combo_ood_n --task_type=$task --shapes BCDEFGHJ --train_n_total_values 3 4 5 6 7 8 9 --test_n_total_values 3 4 5 6 7 8 9 10 11 12 13 14 15 16 --curriculum_train_ratio=0.5 --seed=$seed --curriculum_seed=$seed --size=$test_size --noise_level=$noise_level --solarize --n_shapes=25 --grid=6 --n_glimpses=22 --polar --scaling=log --luminances 0.1 0.4 0.7 $radius_flag $logscale_flag $revisit_flag $target_format_flag $coverage_flag $coverage_f_max_flag $coverage_tol_flag $timesteps_flag $timesteps_rho_min_flag $coverage_resamples_flag $grid_geometry_flag

# Test: trained combos x OOD N
python3 datasets/dataset_generator.py --curriculum=$curriculum --dataset_split=test --test_condition=seen_combo_ood_n --task_type=$task --shapes BCDEFGHJ --train_n_total_values 3 4 5 6 7 8 9 --test_n_total_values 3 4 5 6 7 8 9 10 11 12 13 14 15 16 --curriculum_train_ratio=0.5 --seed=$seed --curriculum_seed=$seed --size=$test_size --noise_level=$noise_level --solarize --n_shapes=25 --grid=6 --n_glimpses=22 --polar --scaling=log --luminances 0.1 0.4 0.7 $radius_flag $logscale_flag $revisit_flag $target_format_flag $coverage_flag $coverage_f_max_flag $coverage_tol_flag $timesteps_flag $timesteps_rho_min_flag $coverage_resamples_flag $grid_geometry_flag

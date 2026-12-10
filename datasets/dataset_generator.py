"""Generates image datasets for training neural networks on numerical reasoning.

Images

author: Jessica Thompson
date: 2023-06-13
"""
import os
import sys
from itertools import product
import random
from math import isclose
import argparse
import numpy as np

# multifield_coverage.py lives at the repo root; this script's own directory (datasets/) is what
# normally ends up on sys.path when run directly, not the repo root, so add it explicitly.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import multifield_coverage
import pandas as pd
import xarray as xr
import torch
from torch import nn
from matplotlib import pyplot as plt
from tqdm import tqdm
from sklearn.metrics.pairwise import euclidean_distances
from skimage.transform import warp_polar
from itertools import combinations
from itertools import combinations_with_replacement, permutations
from collections import Counter
from pathlib import Path
import json
from math import ceil
from collections import defaultdict

# import symbolic_model as solver
from letters import get_alphabet, get_alphabet_5x5
from combo_splits import build_combo_splits_by_k
from curriculum_presets import resolve_curriculum_preset
from curriculum_paths import build_curriculum_filename
from task_restrictions import get_task_restrictions, minimum_total_for_k, counts_are_valid
import utils


def balanced_pair_split(k, labels=None, seed=0):
    if labels is None:
        labels = [f"L{i}" for i in range(k)]
    else:
        labels = list(labels)
        if len(labels) != k:
            raise ValueError("labels length must equal k")
    all_pairs = list(combinations(labels, 2))
    n_total_pairs = len(all_pairs)

    rng = np.random.default_rng(seed)
    def split_once():
        idx = rng.permutation(np.arange(n_total_pairs))
        half = n_total_pairs // 2
        return [all_pairs[i] for i in idx[:half]], [all_pairs[i] for i in idx[half:]]

    def counts(group):
        c = Counter()
        for a,b in group:
            c[a]+=1; c[b]+=1
        return c

    for _ in range(2000):
        A,B = split_once()
        cA, cB = counts(A), counts(B)
        if all(abs(cA[l]-cB[l]) <= 1 for l in labels):
            return A, B
    raise RuntimeError("Could not find balanced split")

def balanced_subset_split(labels, subset_size=2, seed=0):
    labels = list(labels)
    if subset_size < 1 or subset_size > len(labels):
        raise ValueError(f"subset_size must be in [1, {len(labels)}], got {subset_size}")

    all_sets = list(combinations(labels, subset_size))
    n_total = len(all_sets)

    rng = np.random.default_rng(seed)

    def split_once():
        idx = rng.permutation(np.arange(n_total))
        half = n_total // 2
        return [all_sets[i] for i in idx[:half]], [all_sets[i] for i in idx[half:]]

    def counts(group):
        c = Counter()
        for subset in group:
            for lab in subset:
                c[lab] += 1
        return c

    for _ in range(2000):
        A, B = split_once()
        cA, cB = counts(A), counts(B)
        # ensure every label has very similar counts across halves
        if all(abs(cA[l] - cB[l]) <= 1 for l in labels):
            return A, B

    raise RuntimeError("Could not find balanced subset split")


def weighted_pair_split(labels, mix=0.7, seed=0):
    rng = np.random.default_rng(seed)
    pairs = list(combinations(labels, 2))
    rng.shuffle(pairs)
    cutoff = int(len(pairs) * mix)
    print(f"Weighted pair split with mix={mix}: {cutoff} train pairs, {len(pairs)-cutoff} test pairs")
    return pairs[:cutoff], pairs[cutoff:]

@staticmethod
def assign_min_background(num, shapes_set, fixed_background_shape, task_type='min'):
    """
    Assigns one special shape (min or max) and the rest as background.
    Returns a shuffled list of shape indices.
    """
    # Choose special and background shapes
    background_shape = fixed_background_shape
    candidate_shapes = [s for s in shapes_set if s != background_shape]
    if not candidate_shapes:
        print("Warning: No candidate shapes found different from background.")
        candidate_shapes = [background_shape]
    special_shape = np.random.choice(candidate_shapes)

    # Decide counts
    if task_type == 'min':
        # special gets fewer than background
        special_count = np.random.randint(1, num)
        background_count = num - special_count
        if background_count <= special_count:
            background_count = special_count + 1
            special_count = num - background_count
    else:  # 'max'
        # special gets more than background
        special_count = np.random.randint((num // 2) + 1, num)
        background_count = num - special_count

    shape_assign = [special_shape] * special_count + [background_shape] * background_count
    np.random.shuffle(shape_assign)
    return np.array(shape_assign, dtype=int)

@staticmethod
def assign_minmax_class_counts(classes, num_targets):
    """
    Arguments:
        classes: list of class labels (e.g. [1, 3])
        num_targets: total number of targets to assign (e.g. 10)
    Assigns targets to classes so that not all class counts are equal.
    (Forbids the case where every class has the same count.)
    Returns a list of class labels for each target.
    """
    # print(f"Assigning {num_targets} targets to classes {classes} with not-all-equal counts.")
    n_classes = len(classes)
    possible_counts = []

    # generate all possible count combinations
    for counts in combinations_with_replacement(range(1, num_targets + 1), n_classes):
        if sum(counts) == num_targets:
            # Forbid all counts equal case
            if len(set(counts)) == 1:
                continue
            # add all permutations of this count combination
            for perm in set(permutations(counts)):
                possible_counts.append(perm)

    if not possible_counts:
        raise ValueError(f"Cannot assign {num_targets} targets to {n_classes} classes with not-all-equal counts.")

    # sample an index according to probs
    idx = np.random.choice(len(possible_counts))
    chosen_counts = possible_counts[idx]

    # build labels list
    labels = []
    for cls, count in zip(classes, chosen_counts):
        labels.extend([cls] * count)
    np.random.shuffle(labels)
    # print("labels:", labels)
    return labels

class DatasetGenerator:
    """Class for generating and glimpsing images with variable numbers of alphanumeric characeters."""
    def __init__(self, conf):
        random.seed(conf.seed)
        np.random.seed(conf.seed)
        self.n_shapes = conf.n_shapes  # total number of possible shape classes, the length of any shape vectors, e.g. 25
        self.n_glimpses = conf.n_glimpses
        self.conf = conf
        self.eps = 1e-7
        self.char_width = 5 if conf.transform else 4
        self.char_height = 5
        self.border = 6
        self.shape_holder = np.zeros((self.char_height, self.char_width))
        self.logscale = conf.logscale
        self.multifield_cfg = multifield_coverage.glimpse_config({'type': 'multifield'})
        # --coverage=partial exclusions must be recoverable under a *sparse* 5-field encoding
        # (fovea + 1 ring x 4 sectors) as well as the actual 25-field one -- a harder, more
        # conservative joint check than just the 25-field encoding alone.
        self.coverage_check_cfgs = [
            multifield_coverage.glimpse_config({
                'type': 'multifield', 'fovea_plateau': 0.5, 'ring_centres': [1.0],
                'n_sectors': 4, 'ring_outer_plateau': 4.0,
            }),
            self.multifield_cfg,
        ]
        # global GRID, GRID_SIZE, CENTROID_ARRAY, POSSIBLE_CENTROIDS
        # global PIXEL_HEIGHT, PIXEL_WIDTH, MAP_SCALE_PIXEL

        if conf.grid == 3:
            self.grid = [0.2, 0.5, 0.8]
        elif conf.grid == 9:
            self.grid = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
        else:
            # print('Grid size not implemented')
            self.grid = np.linspace(0.1, 0.9, conf.grid, dtype=np.float32)

        self.ncols = len(self.grid)

        if conf.transform:
            self.pixel_height = ((self.char_height + 1) * self.ncols) - 1 # Need to make images symmetrical for the transformations to work properly
            self.pixel_width = ((self.char_width + 1) * self.ncols) - 1
            self.pixel_X = [col*(self.char_width + 1) for col in range(self.ncols)]   #[1, 6, 11] # col *5 + 1
            self.pixel_Y = [row*(self.char_height + 1) for row in range(self.ncols)]
        else:
            self.pixel_height = (self.char_height + 2) * self.ncols
            self.pixel_width = (self.char_width + 2) * self.ncols
            self.pixel_X = [col*(self.char_width + 2) + 1 for col in range(self.ncols)]   #[1, 6, 11] # col *5 + 1
            self.pixel_Y = [row*(self.char_height + 2) + 1 for row in range(self.ncols)]
        self.image_height = self.pixel_height + self.border
        self.image_width = self.pixel_width + self.border
        self.pixel_topleft = [(x, y) for (x, y) in product(self.pixel_X, self.pixel_Y)]
        self.possible_centroids = [(x, y) for (x, y) in product(self.grid, self.grid)]
        self.centroid_array = np.array(self.possible_centroids)
        # POSSIBLE_CENTROIDS = POSSIBLE_CENTROIDS.copy()
        # if conf.distract_corner:
        #     del POSSIBLE_CENTROIDS[0]
        # Map from the 1x1 reference frame to the x,y coordinate of the top left pixel for the corresponding slot
        self.map_scale_pixel = {scaled:pixel for scaled,pixel in zip(self.possible_centroids, self.pixel_topleft)}
        self.grid_size = len(self.possible_centroids)
         
    def get_xy_coords(self, numerosity, n_distract, noise_level, challenge, policy, config=None,
                       shapes_set=None, distinctiveness=None, task_type=None, chosen_pair=None,
                       forced_shape_assign=None, forced_objects2count=None, forced_distractors=None):
        """Randomly select n spatial locations and take noisy observations of them.

        Objects are placed on a grid within a 1x1 square. In the case of a 3x3
        grid, there are nine possible true locations corresponding to
        product([0.2, 0.5, 0.8], [0.2, 0.5, 0.8])

        These objects generate a sequence of glimpse coordinates within the same
        1x1 space, according to a saliency map.
        
        This generates an abstract set of coordinates which may or maynot be
        used to then synthesize glimpes of an image. Some of the variable naming
        is confusing as a consequence of having originally written this for
        toy simulations without images.

        TODO: change how I parameterize noise level to be more intuitive. Make it
        as fraction of distance between objects in the scaled 1x1 space. 0.57
        creates good distribution over integration scores
        
        Arguments:
            numerosity (int): how many obejcts to place
            noise level (float): how noisy are the observations. nl*0.1/2 = scale. nl*0.1 = cutoff
            items in the array (not including any random glimpses)
            distract (bool): Whether to include distractor objects

        Returns:
            array: x,y coordinates of the glimpses (noisy observations)
            array: symbolic rep (index into grid) of the glimpsed objects, which true locations
            array: x,y coordinates of the above
        """
        # numerosity = 4
        # noise_level = 1.6
        # nl = 1
        nl = 0.1 * noise_level
        # min_dist = 0.3
        # n_glimpses = 4

        if '+random' in challenge:
            # Number of random glimpses to be included in the set of glimpes
            n_rand_gl = random.choice([0, 1, 2])
            # Total number of glimpses should still be constant, so if adding less
            # than two random glimpses, add extra glimpses generated by items
            n_glimpses = self.n_glimpses + 2 - n_rand_gl
        else:
            n_glimpses = self.n_glimpses

        n_symbols = len(self.possible_centroids)
        # Randomly select where to place objects -- unless forced_objects2count/forced_distractors
        # pin the scene layout to a prior call's (used by --coverage_resamples: independent
        # glimpse-sequence/exclusion-set redraws of the SAME scene, not a new random scene).
        locations = range(1, n_symbols) if 'corner' in challenge else range(0, n_symbols)
        objects2count = list(forced_objects2count) if forced_objects2count is not None else random.sample(locations, numerosity)
        object_coords = [self.possible_centroids[i] for i in objects2count]
        distractors = []
        if 'distract' in challenge:
            # randomly choose whether to place 0, 1, or 2 distractor objects
            # n_distract = random.choice([0, 1, 2])
            # select where to place distractor(s)
            empty_locs = [i for i in range(n_symbols) if i not in objects2count]
            if forced_distractors is not None:
                distractors = list(forced_distractors)
            elif n_distract > 0:
                if 'corner' in challenge:
                    distractors = [0 for _ in range(n_distract)]
                else:
                    distractors = random.sample(empty_locs, n_distract)
            if 'boost_target' in challenge:
                all_objects = objects2count + distractors + objects2count
                assert n_glimpses >= len(all_objects)
            elif 'only_target' in challenge:
                all_objects = objects2count
            else:
                all_objects = objects2count + distractors
        else:
            all_objects = objects2count

        excluded = []
        if getattr(config, 'coverage', 'full') == 'partial' and len(objects2count) > 0:
            # Pick a recoverable exclusion set from objects2count (never distractors) via the same
            # shape assignment get_shape_coords will use later (forced_shape_assign carries it
            # forward so the two stay in sync, see generate_one_example) -- then drop those slots
            # from the glimpse-candidate pool. The excluded objects stay in the SCENE (objects2count/
            # distractors, returned below, are untouched), so get_shape_coords's item_coords/
            # calculate_proximity(_multifield) still let them leak peripheral evidence into nearby
            # glimpses -- the mechanism that makes recovery possible in the first place.
            shape_assign = self._assign_shape_classes(
                shapes_set, distinctiveness, len(objects2count), task_type,
                chosen_pair=chosen_pair, forced_shape_assign=forced_shape_assign,
            )
            self._coverage_shape_assign = shape_assign
            shape_map_vec = np.ones((self.grid_size,)) * -1
            for obj, shp in zip(objects2count, shape_assign):
                shape_map_vec[obj] = shp
            for d in distractors:
                shape_map_vec[d] = 0  # distractor_shape, see get_shape_coords
            feature_map = np.where(shape_map_vec == -1, self.n_shapes, shape_map_vec).astype(np.int64)
            if getattr(config, 'symbolic_target_format', 'flat') == 'multifield':
                Ks = [multifield_coverage.kernel_table(cfg, self.grid_size) for cfg in self.coverage_check_cfgs]
            else:
                # flat/pooled evidence has no per-ring/sector resolution -- check recoverability
                # under the matching pooled kernel instead of the (unearned) multi-field one.
                Ks = [self._pooled_kernel_table()]
            occupied_slots = np.array(objects2count + distractors, dtype=np.int64)
            f_max = getattr(config, 'coverage_f_max', 0.5)
            tol = getattr(config, 'coverage_tol', 0.2)
            rng = np.random.default_rng()
            # Per scene, how much of it to exclude is itself drawn fresh (f ~ U(0, f_max)), not
            # always the maximum f_max allows -- otherwise every partial-coverage scene is
            # excluded at the hardest difficulty every time, instead of training across the full
            # range from near-full coverage up to f_max.
            f_drawn = rng.uniform(0.0, f_max)
            k_target = min(round(f_drawn * len(objects2count)), len(objects2count) - 1)
            excluded = []
            if k_target > 0:
                for o in rng.permutation(objects2count):
                    if len(excluded) >= k_target:
                        break
                    candidate = excluded + [int(o)]
                    if all(
                        multifield_coverage.recoverable(
                            [feature_map], [self.n_shapes], occupied_slots, candidate, K, tol
                        )
                        for K in Ks
                    ):
                        excluded = candidate
            if excluded:
                excluded_set = set(excluded)
                all_objects = [o for o in all_objects if o not in excluded_set]
        else:
            self._coverage_shape_assign = None

        # --coverage=partial objects stay in the scene but k=len(excluded) of them are never
        # fixated -- k feeds into the variable-timestep formula below (k=0 when --coverage=full).
        # Doesn't apply to 'all_slots', a separate deterministic every-grid-slot-once mode.
        if policy != 'all_slots' and getattr(config, 'timesteps', 'fixed') == 'variable':
            k_excluded = len(excluded)
            n_fixated = max(len(objects2count) - k_excluded, 0)
            train_vals = getattr(config, 'train_n_total_values_list', None) or getattr(config, 'train_n_total_values', None)
            denom = max(train_vals) if train_vals else max(numerosity, 1)
            rho_min = getattr(config, 'timesteps_rho_min', 1.0)
            rho_max = max(rho_min, n_glimpses / denom)
            rho = np.random.uniform(rho_min, rho_max)
            gl_n = int(np.clip(np.ceil(n_fixated * rho), 1, n_glimpses))
        else:
            gl_n = n_glimpses
        self._last_real_glimpses = gl_n

        if policy == 'random':
            glimpse_coords = np.array([(np.random.uniform(0.05, 0.95), np.random.uniform(0.05, 0.95)) for _ in range(gl_n)])
            glimpsed_objects = np.array([-1 for _ in range(gl_n)])
            coords_glimpsed_objects = [self.possible_centroids[0] for _ in range(gl_n)]
            if gl_n < n_glimpses:
                pad_n = n_glimpses - gl_n
                glimpse_coords = np.concatenate([glimpse_coords, np.tile(glimpse_coords[-1], (pad_n, 1))], axis=0)
                glimpsed_objects = np.concatenate([glimpsed_objects, np.full(pad_n, glimpsed_objects[-1])])
                coords_glimpsed_objects = coords_glimpsed_objects + [coords_glimpsed_objects[-1]] * pad_n
        else:
            if policy == 'all_slots':
                assert self.n_glimpses == len(self.possible_centroids)
                glimpsed_objects = [i for i in range(len(self.possible_centroids))]
                random.shuffle(glimpsed_objects)
                coords_glimpsed_objects = [self.possible_centroids[object] for object in glimpsed_objects]
            elif getattr(config, 'revisit_with_replacement', False):
                # Each glimpse is associated with an object idx. First pass guarantees
                # every object is glimpsed at least once; remaining glimpses are drawn
                # i.i.d. with replacement from all objects -- matches the small model's
                # sample_loc_sequence_cover_all_occupied (simpleRNN_dataset.py), which
                # samples extra visits with replacement rather than tiling full repeats.
                first_pass = all_objects.copy()
                random.shuffle(first_pass)
                n_remaining = gl_n - len(first_pass)
                if n_remaining > 0:
                    glimpse_candidates = first_pass + random.choices(all_objects, k=n_remaining)
                else:
                    glimpse_candidates = first_pass

                glimpsed_objects = glimpse_candidates[:gl_n]
                random.shuffle(glimpsed_objects)
                coords_glimpsed_objects = [self.possible_centroids[object] for object in glimpsed_objects]
            else:
                # Each glimpse is associated with an object idx
                # All objects must be glimpsed, but the glimpse order should be random
                glimpse_candidates = all_objects.copy()
                while len(glimpse_candidates) < gl_n:
                    to_append = glimpse_candidates.copy()
                    random.shuffle(to_append)
                    glimpse_candidates += to_append

                glimpsed_objects = glimpse_candidates[:gl_n]
                random.shuffle(glimpsed_objects)
                coords_glimpsed_objects = [self.possible_centroids[object] for object in glimpsed_objects]

            # Take noisy observations of glimpsed objects
            # variance is squared standard deviation

            glimpse_coords = []
            for x,y in coords_glimpsed_objects:
                noise_x, noise_y  = np.random.multivariate_normal([0,0], [[nl**2, 0],[0, nl**2]], 1)[0]
                coordx = noise_x + x
                coordy = noise_y + y
                while coordx > 1 or coordx < 0 or coordy > 1 or coordy < 0:
                    noise_x, noise_y  = np.random.multivariate_normal([0,0], [[nl**2, 0],[0, nl**2]], 1)[0]
                    coordx = noise_x + x
                    coordy = noise_y + y
                glimpse_coords.append((coordx, coordy))

            # noise_x = np.random.normal(loc=0, scale=nl/2, size=n_glimpses)
            # noise_y = np.random.normal(loc=0, scale=nl/2, size=n_glimpses)
            # Sample from 2d Gaussian instead of 2 1d
            # noise_xy = np.random.multivariate_normal([0,0], [[nl**2, 0],[0, nl**2]], n_glimpses)
            # Enfore a hard bound on how far the glimpse coordinate can be from the item that generated it.
            # TODO: if you ever want to generate sample from truncated guassians again, reimplement to sample from 2d 
            # gauss instead of from 2 1d
            # if truncate:
            #     print('not implemented truncated version')
            # while any(abs(noise_x) > nl):
            #     idx = np.where(abs(noise_x) > nl)[0]
            #     noise_x[idx] = np.random.normal(loc=0, scale=nl, size=len(idx))
            # while any(abs(noise_y) > nl):
            #     idx = np.where(abs(noise_y) > nl)[0]
            #     noise_y[idx] = np.random.normal(loc=0, scale=nl, size=len(idx))
            # # Add noise to generate sequence of saccadic targets
            # noise_xy = zip(noise_x, noise_y)
            # glimpse_coords = [(x+del_x, y+del_y) for ((x,y), (del_x, del_y)) in zip(coords_glimpsed_objects, noise_xy)]

            # Add 0,1 or 2 random glimpses
            if 'random' in challenge:
                for r_gl in range(n_rand_gl):
                    glimpse_coords.append((np.random.uniform(0.05, 0.95), np.random.uniform(0.05, 0.95)))
                    # glimpsed_objects.append(None)
                # shuffle order of glimpses
                random.shuffle(glimpse_coords)
            glimpse_coords = np.array(glimpse_coords, dtype=np.float32)
            glimpsed_objects = np.array(glimpsed_objects)
            coords_glimpsed_objects = np.array(coords_glimpsed_objects)
            if len(glimpse_coords) < n_glimpses:
                # --timesteps=variable ran out of its budget before filling the full fixed-length
                # sequence -- pad by repeating the last (real) glimpse. A constant repeated glimpse
                # adds no new evidence, so reading the map at the full sequence length afterwards is
                # equivalent to reading it at the real length T -- no changes needed downstream
                # (loaders.py/trainers.py) to know T.
                pad_n = n_glimpses - len(glimpse_coords)
                glimpse_coords = np.concatenate([glimpse_coords, np.tile(glimpse_coords[-1], (pad_n, 1))], axis=0)
                glimpsed_objects = np.concatenate([glimpsed_objects, np.full(pad_n, glimpsed_objects[-1], dtype=glimpsed_objects.dtype)])
                coords_glimpsed_objects = np.concatenate([coords_glimpsed_objects, np.tile(coords_glimpsed_objects[-1], (pad_n, 1))], axis=0)
        return glimpse_coords, glimpsed_objects, coords_glimpsed_objects, objects2count, distractors
    
    def calculate_proximity(self, glimpse_coords, item_coords, item_slots, shape_map):
        """Calculate proximity of fixation point to nearby item shape categories. 
        
        e.g. proximity to the letter A will be the first element of the vector, 
        which may be greater than 1 if there are multiple As in the vicinity.

        object_idx indexes into the items in the image
        shape_idx indexes into the shape category label 0 (A) through 25 or so

        """
        shape_coords = np.zeros((self.n_glimpses, self.n_shapes), dtype=np.float32)
        # Calculate a weighted 'glimpse label' that indicates the proximity of each
        # glimpse to neighboring shapes
        eu_dist = euclidean_distances(glimpse_coords, item_coords)
        glimpse_idx, object_idx = np.where(eu_dist <= self.shape_max_dist + self.eps)
        shape_idx = [shape_map[obj] for obj in item_slots[object_idx]]
        # proximity = {idx:np.zeros(9,) for idx in glimpse_idx}
        # The same cell of the shape_coords matrix may by incremented several
        # times if there are multiple occurances of a shape "within" a single
        # glimpse.
        eps = 1e-10
        for gl_idx, obj_idx, sh_idx in zip(glimpse_idx, object_idx, shape_idx):
            if self.logscale:
                shape_coords[gl_idx, sh_idx] += -np.log(eu_dist[gl_idx, obj_idx]+eps)
            else:
                if self.shape_max_dist != 0:
                    prox = 1 - (eu_dist[gl_idx, obj_idx]/self.shape_max_dist)
                else:  # avoid division by zero
                    prox  = 1
                # print(f'gl:{gl_idx} obj:{obj_idx} sh:{sh_idx}, prox:{prox}')
                shape_coords[gl_idx, sh_idx] += prox

        # logscale
        return shape_coords

    def _pooled_kernel_table(self):
        """K (gaze slot, object slot, field=1): the exact same radius cutoff (self.shape_max_dist)
        and falloff (log if self.logscale, else linear) calculate_proximity uses for flat/pooled
        evidence -- as a single aggregate field, for the --coverage=partial recoverability check
        when --symbolic_target_format=flat, so the check matches what the model actually receives
        (the multi-field kernel assumes per-ring/sector resolution flat evidence doesn't have)."""
        d = euclidean_distances(self.centroid_array, self.centroid_array)
        within = d <= self.shape_max_dist + self.eps
        if self.logscale:
            k = -np.log(d + 1e-10)
        elif self.shape_max_dist != 0:
            k = np.clip(1.0 - d / self.shape_max_dist, 0.0, None)
        else:
            k = np.ones_like(d)
        return np.where(within, k, 0.0)[:, :, None]

    def _draw_coverage_pool(self, to_count, distractors, shape_map, config, n_sets):
        """n_sets independently-grown MAXIMAL recoverable exclusion sets over `to_count`
        (objects2count) -- each greedily grown as large as possible up to k_max =
        min(round(coverage_f_max * N), N - 1), exactly matching the reference's
        dorsal/coverage.py maximal_recoverable_sets (same k_max formula, same greedy-grow-while-
        recoverable algorithm). This pool only has to be computed once, at generation time --
        growing it bigger doesn't cost anything the actual training exclusion fraction depends on,
        since loaders.py's CoveragePoolTensorDataset draws its OWN fresh f ~ U(0, coverage_f_max)
        every access and takes a random k-subset of whichever stored set is large enough, matching
        the reference's own two-stage design (store maximal, subsample fresh at use-time) rather
        than baking one fixed exclusion fraction per set. Returns a boolean (n_sets, len(to_count))
        mask, True = excluded (member of that set, not necessarily what gets excluded this access)."""
        N = len(to_count)
        if N == 0:
            return np.zeros((n_sets, 0), dtype=bool)
        shape_map_vec = np.full(self.grid_size, -1)
        for slot, shp in shape_map.items():
            shape_map_vec[slot] = shp
        feature_map = np.where(shape_map_vec == -1, self.n_shapes, shape_map_vec).astype(np.int64)
        if getattr(config, 'symbolic_target_format', 'flat') == 'multifield':
            Ks = [multifield_coverage.kernel_table(cfg, self.grid_size) for cfg in self.coverage_check_cfgs]
        else:
            Ks = [self._pooled_kernel_table()]
        occupied_slots = np.array(list(to_count) + list(distractors), dtype=np.int64)
        f_max = getattr(config, 'coverage_f_max', 0.5)
        tol = getattr(config, 'coverage_tol', 0.2)
        k_max = min(round(f_max * N), N - 1)
        rng = np.random.default_rng()
        pool = np.zeros((n_sets, N), dtype=bool)
        for s in range(n_sets):
            excluded = []
            if k_max > 0:
                for o in rng.permutation(to_count):
                    if len(excluded) >= k_max:
                        break
                    candidate = excluded + [int(o)]
                    if all(
                        multifield_coverage.recoverable(
                            [feature_map], [self.n_shapes], occupied_slots, candidate, K, tol
                        )
                        for K in Ks
                    ):
                        excluded = candidate
            for o in excluded:
                pool[s, to_count.index(o)] = True
        return pool

    @staticmethod
    def random_positive_composition(total, parts):
        """Sample positive integer counts that sum to total."""
        if parts == 1:
            return np.array([total], dtype=np.int64)
        cuts = np.sort(np.random.choice(np.arange(1, total), size=parts - 1, replace=False))
        return np.diff(np.concatenate([[0], cuts, [total]])).astype(np.int64)

    @staticmethod
    def normalize_sampling_probs(values, weights_by_value=None):
        values = [int(v) for v in values]
        if not values:
            raise ValueError("values cannot be empty when normalizing sampling probabilities")
        if weights_by_value is None:
            probs = np.ones(len(values), dtype=np.float64)
        else:
            probs = np.array([float(weights_by_value.get(v, 0.0)) for v in values], dtype=np.float64)
            if np.any(probs < 0):
                raise ValueError("Sampling weights must be non-negative")
            if probs.sum() <= 0:
                raise ValueError(f"Sampling weights sum to zero for values {values}")
        probs = probs / probs.sum()
        return values, probs

    def sample_curriculum_scene_spec(self, config):
        """Sample one scene spec from the active curriculum/task configuration."""
        curriculum_cfg = getattr(config, 'curriculum_cfg', None)
        if curriculum_cfg is None:
            raise ValueError("sample_curriculum_scene_spec called without an active curriculum config")

        split_name = getattr(config, 'dataset_split', 'train')
        if split_name == 'train':
            candidate_k_values = curriculum_cfg["train_k_values"]
            weight_map = curriculum_cfg["train_sampling_weights"]
        else:
            candidate_k_values = curriculum_cfg["eval_k_values"]
            weight_map = curriculum_cfg["test_sampling_weights"]

        active_n_total_values = getattr(config, 'active_n_total_values', config.n_total_values_list)
        allowed_combos = getattr(config, 'allowed_combinations_by_k', None) or {}

        # Only offer K values that are actually samplable under the currently active
        # combo pool and total-count values -- e.g. a K held out of training entirely
        # has no combos in the train pool, and a K larger than every active total has
        # nowhere to draw counts from. Filtering here (rather than after sampling K)
        # avoids picking a K that's a guaranteed dead end.
        feasible_k_values = [
            k for k in candidate_k_values
            if len(allowed_combos.get(k, [])) > 0
            and any(v >= minimum_total_for_k(config.task_type, k) for v in active_n_total_values)
        ]
        if not feasible_k_values:
            condition = getattr(config, 'test_condition', '')
            condition_note = f" (test_condition='{condition}')" if condition else ''
            raise ValueError(
                f"No feasible K values for split '{split_name}'{condition_note}: "
                f"none of {candidate_k_values} have both a non-empty combo pool and a "
                f"supporting total-count value (active totals={active_n_total_values})."
            )

        k_values, k_probs = self.normalize_sampling_probs(feasible_k_values, weight_map)
        k_unique = int(np.random.choice(k_values, p=k_probs))

        min_total = minimum_total_for_k(config.task_type, k_unique)
        allowed_n_total_values = [v for v in active_n_total_values if v >= min_total]
        total_count = int(np.random.choice(allowed_n_total_values))

        combo_pool = allowed_combos[k_unique]
        unique_shapes = tuple(int(x) for x in combo_pool[np.random.randint(len(combo_pool))])

        counts = self.random_positive_composition(total_count, k_unique)
        if not counts_are_valid(config.task_type, counts):
            for _ in range(10000):
                counts = self.random_positive_composition(total_count, k_unique)
                if counts_are_valid(config.task_type, counts):
                    break
        if not counts_are_valid(config.task_type, counts):
            raise ValueError(
                f"Failed to sample task-valid counts for task '{config.task_type}', "
                f"K={k_unique}, total_count={total_count}"
            )

        shape_assign = np.concatenate([
            np.full((int(cnt),), int(shape), dtype=np.int64)
            for shape, cnt in zip(unique_shapes, counts)
        ])
        np.random.shuffle(shape_assign)

        return {
            "curriculum_name": curriculum_cfg["name"],
            "dataset_split": split_name,
            "k_unique": int(k_unique),
            "unique_shapes": tuple(int(x) for x in unique_shapes),
            "counts": counts.astype(np.int64),
            "shape_assign": shape_assign.astype(np.int64),
            "total_count": int(total_count),
        }
    
    def _assign_shape_classes(self, shapes_set, distinctiveness, num, task_type,
                               chosen_pair=None, forced_shape_assign=None):
        """Decide the per-object shape-class assignment (length `num`, matching objects2count's
        order). Extracted from get_shape_coords -- has no dependency on glimpse_coords, so it can
        run before the glimpse sequence is built (needed by --coverage=partial's recoverability
        check, which must know shape identities before deciding which objects are excludable)."""
        if forced_shape_assign is not None:
            shape_assign = np.asarray(forced_shape_assign, dtype=int)
            if len(shape_assign) != num:
                raise ValueError(
                    f"forced_shape_assign length {len(shape_assign)} does not match number of objects {num}"
                )
        elif (chosen_pair is not None):
            #print(f'Using chosen pair: {chosen_pair}')
            classes = list(chosen_pair)
            # a, b = chosen_pair  # actual shape IDs
            # Use your existing routine: two classes, sum to num, not-all-equal
            shape_assign = assign_minmax_class_counts(classes, num)
        else:
            if getattr(self.conf, 'distinctive_k_values', None):
                shapes_copy = shapes_set.copy()
                random.shuffle(shapes_copy)
                # K == num has no not-all-equal solution (the only count tuple summing to num
                # with num classes is all-1s, which is exactly the forbidden all-equal case).
                feasible_k = [k for k in self.conf.distinctive_k_values if k < num]
                if not feasible_k:
                    feasible_k = [min(self.conf.distinctive_k_values)]
                k = min(np.random.choice(feasible_k), len(shapes_copy))
                shape_subset = shapes_copy[:k]
                shape_assign = assign_minmax_class_counts(shape_subset, num)
            elif distinctiveness == 0:  # All shapes in the image will be the same
                shape = np.random.choice(shapes_set)
                shape_assign = np.repeat(shape, num)
            else:
                shapes_copy = shapes_set.copy()
                random.shuffle(shapes_copy)
                if getattr(self.conf, 'not_all_equal_class_counts', False):
                    # Use the not-all-equal assignment for each distinctiveness value
                    if distinctiveness == 1:
                        shape_assign = assign_minmax_class_counts(shapes_copy, num)
                    elif distinctiveness == 0.6:
                        shape_subset = shapes_copy[:3]
                        shape_assign = assign_minmax_class_counts(shape_subset, num)
                    elif distinctiveness == 0.3:
                        shape_subset = shapes_copy[:2]
                        shape_assign = assign_minmax_class_counts(shape_subset, num)
                else:
                    if distinctiveness == 1: # As distinctive as possible
                        shape_assign = np.tile(shapes_copy, int(np.ceil(num/len(shapes_set))))[:num]
                    elif distinctiveness == 0.6:
                        shape_subset = shapes_copy[:3] # 3 out of 4 shapes (assuming 4 total shapes)
                        shape_assign = np.tile(shape_subset, int(np.ceil(num/len(shape_subset))))[:num]
                    elif distinctiveness == 0.3:
                        shape_subset = shapes_copy[:2] # 2/4 shapes
                        shape_assign = np.tile(shape_subset, int(np.ceil(num/len(shape_subset))))[:num]

                # --- inside get_shape_coords, where you currently handle not_all_equal_class_counts ---
                if getattr(self.conf, 'fixed_background', False):
                    if hasattr(self.conf, 'fixed_background_shape') and self.conf.fixed_background_shape in shapes_set:
                        shape_assign = assign_min_background(num, shapes_set, self.conf.fixed_background_shape, task_type)
        return shape_assign

    def get_shape_coords(self, glimpse_coords, shapes_set, distinctiveness,
                         objects2count, distractors, task_type, chosen_pair=None,
                         forced_shape_assign=None):
        """Generate glimpse shape feature vectors.

        Each object is randomly assigned one shape. The shape feature
        vector indicates the proximity of each glimpse to objects of each shape.
        If there are no objects of shape m within a radius of max_dist from the
        glimpse, the mth element of the shape vector will be 0. If the glimpse
        coordinates are equal to the coordinates of an object of shape m, the mth
        element of the shape feature vector will be 1.

        Args:
            glimpse_coords (array): xy coordinates of the glimpses
            objects (array): Symbolic representation (0-8) of the object locations
            noiseless_coords (array of tuples): xy coordinates of the above
            max_dist (float): maximum distance to use when bounding proximity measure
            shapes_set (list): The set of shape indexes from which shapes should be sampled
            n_shapes (int): how many shapes exist in this world (including other
                            datasets). Must be greater than the maximum entry in
                            shapes_set.
            same (bool): whether all shapes within one image should be identical
            objects2count (list): location indices of objects to count
            distractors (list): location indices of distractor objects

        Returns:
            array: nxn_shapes array where n is number of glimpses.
            dict: maps numbered locations to shape identities
            list: histogram representation of how many of each shape are in the image

        """
        #
        
        distractor_shape = 0
        assert distractor_shape not in shapes_set

        # these two need to be in the same order. unique just sorts them which works but is not necessary
        # item_slots = np.unique(glimpsed_objects) # 
        # unique_objects = np.array(objects2count + distractors)
        # item_coords = np.unique(noiseless_coords, axis=0)
        
        item_slots = np.array([i for i in range(len(self.possible_centroids)) if (i in objects2count or i in distractors)])
        item_coords = np.array([self.possible_centroids[i] for i in item_slots])
        num = len(objects2count)

        shape_assign = self._assign_shape_classes(
            shapes_set, distinctiveness, num, task_type,
            chosen_pair=chosen_pair, forced_shape_assign=forced_shape_assign,
        )

        dist_map = {dist_loc: distractor_shape for dist_loc in distractors}
        shape_map = {object: shape for (object, shape) in zip(objects2count, shape_assign)}
        shape_map.update(dist_map)
        # print(f'objects2count: {objects2count}, distractors: {distractors}')
        # print(f'shape_assign: {shape_assign}, shape_map: {shape_map}')
        # shape_map = {object: shape for (object, shape) in zip(unique_objects, shape_assign)}
        shape_map_vector = np.ones((self.grid_size,)) * -1 # 9 for the 9 locations?
        for object in shape_map.keys():
            shape_map_vector[object] = shape_map[object]
        shape_hist = [sum(shape_map_vector == shape) for shape in range(self.n_shapes)]
        # print(f'shape_map_vector: {shape_map_vector}, hist:{shape_hist}')
        shape_coords = self.calculate_proximity(glimpse_coords, item_coords, item_slots, shape_map)
        # print(f'shape_coords shape:\n{shape_coords.shape}')
        # print(f'shape_coords:\n{shape_coords}')
        # shape_coords[glimpse_idx, shape_idx] = 1 - eu_dist[glimpse_idx, obj_idx]/min_dist
        # make sure each glimpse has at least some shape info (not if random glimpses)
        # assert np.all(shape_coords.sum(axis=1) > 0)
        return shape_coords, shape_map, shape_hist

    def calculate_proximity_multifield(self, glimpse_coords, item_coords, item_slots, shape_map):
        """Multi-field analogue of calculate_proximity: (n_glimpses, n_fields * n_shapes) evidence,
        one 25-field log-polar code per glimpse instead of one flat n_shapes-wide score. Uses
        multifield_coverage.multifield_weights directly (not multifield_evidence, which internally
        re-derives object positions from slot index assuming a different slot-to-coordinate
        convention than ours -- self.grid is linspace(0.1, 0.9, conf.grid), not an 0..1 grid of
        side*granularity sub-units) -- so dx/dy are computed here, in OUR OWN coordinate space,
        converted to slot units via our own grid's spacing, and only the pure (dx, dy, cfg) ->
        weights math is reused."""
        n_fields_ = multifield_coverage.n_fields(self.multifield_cfg)
        if len(item_coords) == 0:
            return np.zeros((len(glimpse_coords), n_fields_ * self.n_shapes), dtype=np.float32)
        slot_size = self.grid[1] - self.grid[0]
        d = (np.asarray(item_coords)[None, :, :] - np.asarray(glimpse_coords)[:, None, :]) / slot_size  # (G, O, 2)
        w = multifield_coverage.multifield_weights(d[..., 0], d[..., 1], self.multifield_cfg)  # (G, O, F)
        shape_idx = np.array([shape_map[s] for s in item_slots])
        onehot = np.eye(self.n_shapes)[shape_idx]  # (O, n_shapes)
        out = np.einsum('gof,ov->gfv', w, onehot)
        return out.reshape(len(glimpse_coords), n_fields_ * self.n_shapes).astype(np.float32)

    def generate_one_example(self, num, n_disract, n_unique, config, chosen_pair=None, scene_spec=None):
        """Synthesize a single toy glimpse sequence and apply symbolic solver."""
        distinctiveness = config.distinctive
        # distract = config.distract
        # rand_g = config.random
        noise_level = config.noise_level
        truncate = config.truncate
        min_pass_count = config.min_pass
        max_pass_count = config.max_pass
        num_low = config.min_num
        num_high = config.max_num
        num_range = [num_low, num_high]
        if scene_spec is not None:
            shapes_set = list(scene_spec['unique_shapes'])
        elif np.isnan(n_unique):
            shapes_set = config.shapes
        else:
            shapes_set = random.sample(config.shapes, n_unique)
        n_shapes = config.n_shapes
        challenge = config.challenge
        task_type = config.task_type
        policy = config.policy

        # if config.distract:
        #     challenge = 'distract'
        # elif config.distract_corner:
        #     challenge = 'distract_corner'
        # elif config.random:
        #     challenge = 'random'
        if config.n_glimpses is not None:
            n_glimpses = config.n_glimpses
        else:
            n_glimpses = num_high 
            if ('distract' in challenge):
                n_glimpses += 2
                num_range[1] += 2
        
        # The number of glimpses will also be increased in the random glimpse
        # condition but they will be added at the end. This parameter therefore is
        # how many glimpses will be generated by objects, not including those that
        # are generated uniform randomly.

        # Synthesize glimpses - paired observations of xy and shape coordinates
        # if xy_max_dist is not None, then glimpse positions are sampled from Gaussians truncated at xy_max_dist
        # shape_max_dist indicates the maximum distance to be included in the proximity score. The shape vector for each
        # glimpse will indicate proximity to nearby shapes within shape_max_dist.
        if truncate:
            # 2 standard deviations
            self.xy_max_dist = 2*(noise_level*0.1) #np.sqrt((noise_level*0.1)**2 + (noise_level*0.1)**2)
            self.shape_max_dist = self.xy_max_dist
        else:
            self.xy_max_dist = None
            self.shape_max_dist = 3*(noise_level*0.1) # 3 standard deviations, 0.22
        if getattr(config, 'what_symbolic_radius', None) is not None:
            # Explicit radius overrides the legacy noise_level-derived one above --
            # only the "what" evidence radius changes, xy_max_dist (glimpse-position
            # truncation, a separate concern) is left as set by the truncate branch.
            self.shape_max_dist = config.what_symbolic_radius
        # 0.12727922061357858
        # min_pass_count, max_pass_count = pass_count_range
        # num_low, num_high = num_range
        # num = random.randrange(num_low, num_high + 1)
        final_pass_count = -1
        # This loop will continue synthesizing examples until it finds one within
        # the desired pass count range. The numerosity is determined before hand so
        # that limiting the pass count doesn't bias the distribution of numerosities
        # TODO: Make this such that pass count range is only considered if included as cli argument. 
        # Otherwise, range set to be inclusive. That way don't need to bother with setting those cli arguments when not relevant
        # while final_pass_count < min_pass_count or final_pass_count > max_pass_count:
        # print(f'Generating example with num: {num}, n_distract: {n_disract}, n_unique: {n_unique}, shapes_set: {shapes_set}, distinctiveness: {distinctiveness}, challenge: {challenge}, policy: {policy}')
        forced_shape_assign = None if scene_spec is None else scene_spec['shape_assign']
        xy_coords, objects, noiseless_coords, to_count, distractors = self.get_xy_coords(
            num, n_disract, noise_level, challenge, policy, config=config,
            shapes_set=shapes_set, distinctiveness=distinctiveness, task_type=task_type,
            chosen_pair=chosen_pair, forced_shape_assign=forced_shape_assign,
        )
        # --timesteps=variable: the real (pre-padding) glimpse count get_xy_coords just drew,
        # saved so trainers.py can read the map out at the real stopping point instead of always
        # the last (possibly many-times-repeated) padding step -- see n_real_glimpses below.
        gl_n_base = self._last_real_glimpses
        # print(f'num: {num}, objects: {objects}, to_count: {to_count}, distractors: {distractors}')
        if getattr(config, 'coverage', 'full') == 'partial' and self._coverage_shape_assign is not None:
            # Reuse the exact shape assignment get_xy_coords already decided the exclusion set
            # from, so the scene's shapes don't get silently re-randomized here.
            forced_shape_assign = self._coverage_shape_assign
        shape_coords, shape_map, shape_hist = self.get_shape_coords(
            xy_coords, shapes_set, distinctiveness, to_count, distractors,
            task_type, chosen_pair, forced_shape_assign=forced_shape_assign
        )
        if getattr(config, 'symbolic_target_format', 'flat') == 'multifield':
            item_slots = np.array([i for i in range(len(self.possible_centroids)) if (i in to_count or i in distractors)])
            item_coords = np.array([self.possible_centroids[i] for i in item_slots])
            shape_coords_multifield = self.calculate_proximity_multifield(xy_coords, item_coords, item_slots, shape_map)
        else:
            item_slots = item_coords = None
            shape_coords_multifield = None

        # --coverage=partial: a precomputed pool of n_sets independently-drawn recoverable
        # exclusion sets, plus every real object's own (jittered) glimpse evidence computed once
        # -- not a few fully-baked fixation sequences. A glimpse's evidence depends on WHERE it
        # looks, not WHEN in the sequence, so loaders.py's on-the-fly sampler can draw a fresh
        # exclusion-set choice, order and --timesteps=variable length every single access (every
        # epoch) by indexing this table, with no evidence recomputation needed -- matching the
        # reference's own per-epoch fixation redraw instead of cycling a handful of fixed options.
        n_sets = getattr(config, 'coverage_resamples', 1) if getattr(config, 'coverage', 'full') == 'partial' else 0
        if n_sets > 0:
            if item_slots is None:
                item_slots = np.array([i for i in range(len(self.possible_centroids)) if (i in to_count or i in distractors)])
                item_coords = np.array([self.possible_centroids[i] for i in item_slots])
            coverage_pool_mask = self._draw_coverage_pool(to_count, distractors, shape_map, config, n_sets)
            nl = 0.1 * noise_level
            per_object_xy = np.zeros((len(to_count), 2), dtype=np.float32)
            for i, obj in enumerate(to_count):
                ox, oy = self.possible_centroids[obj]
                while True:
                    noise_x, noise_y = np.random.multivariate_normal([0, 0], [[nl**2, 0], [0, nl**2]], 1)[0]
                    coordx, coordy = noise_x + ox, noise_y + oy
                    if 0 <= coordx <= 1 and 0 <= coordy <= 1:
                        break
                per_object_xy[i] = (coordx, coordy)
            # calculate_proximity hardcodes its output to (self.n_glimpses, n_shapes) regardless
            # of input length (unlike calculate_proximity_multifield, which matches it exactly) --
            # slice to the real per-object count before using.
            per_object_evidence = self.calculate_proximity(per_object_xy, item_coords, item_slots, shape_map)[:len(to_count)]
            per_object_evidence_multifield = (
                self.calculate_proximity_multifield(per_object_xy, item_coords, item_slots, shape_map)
                if getattr(config, 'symbolic_target_format', 'flat') == 'multifield' else None
            )
        else:
            coverage_pool_mask = None
            per_object_xy = None
            per_object_evidence = None
            per_object_evidence_multifield = None

        # print("To count", to_count)
        # Generate one-hot encoding of shape identity for each glimpse
        # shape_map: {slot_index: shape_id}
        num_shapes = self.n_shapes
        glimpse_onehot = np.zeros((self.n_glimpses, num_shapes), dtype=np.float32)

        # # record which slot each glimpse looked at – saved in xy_coords/objects earlier
        # print("--- objects debug ---")
        # print("objects (glimpsed slots):", objects)
        # print("to_count (target slots):", to_count)
        # print("slot → shape (sample):", [(slot, shape_map[slot]) for slot in objects])
        # print("----------------------")

        for g_idx, slot_idx in enumerate(objects):
            shape_id = shape_map[slot_idx]
            glimpse_onehot[g_idx, shape_id] = 1.0

        # print(f'shape_coords:\n{shape_coords.shape}, shape_map: {shape_map}, shape_hist: {shape_hist}')
        min_count = np.min([c for c in shape_hist if c > 0]) if np.any(shape_hist) else 0 # minimum number of any shape in the image
        max_count = np.max([c for c in shape_hist if c > 0]) if np.any(shape_hist) else 0
        # print(f'min_count: {min_count}, max_count: {max_count}')

        # Initialize records
        # example = solver.GlimpsedImage(xy_coords, shape_coords, shape_map, shape_hist, objects, max_dist, num_range)
        # pass_count = 0
        # done = example.check_if_done(pass_count)

        # # First pass
        # example.process_xy()
        # if not done:
        #     pass_count += 1
        #     done = example.check_if_done(pass_count)
        # initial_candidates = example.candidates.copy()
        # initial_filled_locations = example.filled_locations.copy()
        # while not done and pass_count < max_pass_count:
        #     pass_count += 1

        #     tbr = example.to_be_resolved

        #     keys = list(tbr.keys())
        #     idx = keys[0]
        #     cand_list, loc_list = tbr[idx]
        #     new_object_idxs = example.use_shape_to_resolve(idx, cand_list)

        #     for loc in new_object_idxs:
        #         example.toggle(idx, loc)

        #     # Check if done
        #     done = example.check_if_done(pass_count)

        # if not done:
        #     # print('DID NOT SOLVE \r')
        #     example.pred_num = example.lower_bound
        #     # example.plot_example(pass_count)

        # final_pass_count = pass_count
        # unique_objects = set(example.objects)
        all_objects = to_count + distractors
        shape_counts = np.zeros(self.n_shapes, dtype=np.int32)
        for slot in all_objects:
            class_idx = shape_map[slot]
            shape_counts[class_idx] += 1
        filled_locations = [1 if i in all_objects else 0 for i in range(self.grid_size)]

        locations_class_index = np.zeros(self.grid_size, dtype=int)
        for slot, class_idx in shape_map.items():
            locations_class_index[slot] = class_idx
        # print("locations class index:", locations_class_index)

        locations_class_min = np.zeros(self.grid_size, dtype=int)
        locations_class_max = np.zeros(self.grid_size, dtype=int)

        counts_per_shape = {}
        for slot in to_count:
            class_idx = shape_map[slot]
            counts_per_shape[class_idx] = counts_per_shape.get(class_idx, 0) + 1

        if counts_per_shape:
            min_count = min(counts_per_shape.values())
            max_count = max(counts_per_shape.values())
            min_shapes = {cls for cls, cnt in counts_per_shape.items() if cnt == min_count}
            max_shapes = {cls for cls, cnt in counts_per_shape.items() if cnt == max_count}

            for slot in to_count:
                class_idx = shape_map[slot]
                if class_idx in min_shapes:
                    locations_class_min[slot] = 1
                if class_idx in max_shapes:
                    locations_class_max[slot] = 1
        # print("locations class min:", locations_class_min)
        # print("locations class max:", locations_class_max)

        locations_2count = [1 if i in to_count else 0 for i in range(self.grid_size)]
        # print("locations to count:", locations_2count)
        locations_dist = [1 if i in distractors else 0 for i in range(self.grid_size)]
        # print("locations of distractors:", locations_dist)
        # these won't be exactly correct because of the small outerborder.
        target_coords_1x1 = [self.possible_centroids[target] for target in to_count]
        distract_coords_1x1 = [self.possible_centroids[distract] for distract in distractors]
        # print('Shapes:', shape_map)
        # print('Chosen pair:', chosen_pair)
        # print('Min Count:', min_count)
        # print("Total nr of objects:", num)
        # print("shape counts:", shape_counts)
        # print("shape hist:", shape_hist)
        example_dict = {'glimpse_coords_1x1': xy_coords, 'symbolic_shape': shape_coords,
                        'numerosity_target': num,
                        'numerosity_dist': len(distractors),
                        'numerosity_min': min_count, # minimum number of any shape in the image
                        'numerosity_max': max_count, # maximum number of any shape in the image
                        'num_unique': n_unique,
                        'glimpse_shape_onehot': glimpse_onehot, # one-hot encoding of shape identity for each glimpse
                        # 'num_min': example.min_num,
                        # 'predicted_num': example.pred_num, 'count': example.count,
                        'locations': filled_locations,
                        'locations_class_min': locations_class_min,
                        'locations_class_max': locations_class_max,
                        'locations_class_index': locations_class_index,
                        'locations_count': locations_2count,
                        'shape_counts': shape_counts,
                        'locations_distract': locations_dist,
                        'object_coords': noiseless_coords,
                        'shape_map': shape_map,
                        # 'pass_count': pass_count, 'unresolved_ambiguity': not done,
                        # 'special_xy': example.special_case_xy,
                        # 'special_shape': example.special_case_shape,
                        # 'lower_bound': example.lower_bound,
                        # 'upper_bound': example.upper_bound,
                        # 'min_shape': example.min_shape, 
                        # 'initial_candidates': initial_candidates,
                        # 'initial_filled_locations': initial_filled_locations,
                        'shape_hist': shape_hist,
                        'shape_counts': shape_counts,
                        'target_coords_1x1': target_coords_1x1,
                        'distract_coords_1x1': distract_coords_1x1
                        }
        if shape_coords_multifield is not None:
            example_dict['symbolic_shape_multifield'] = shape_coords_multifield
        example_dict['n_real_glimpses'] = gl_n_base
        if coverage_pool_mask is not None:
            # Padded to n_glimpses along the object axis (N, the real object count, is always <=
            # n_glimpses) purely for uniform array storage; coverage_pool_n_real marks the valid
            # prefix loaders.py actually uses.
            max_n = self.n_glimpses
            n_real = per_object_xy.shape[0]
            pad_xy = np.zeros((max_n, 2), dtype=np.float32)
            pad_xy[:n_real] = per_object_xy
            pad_ev = np.zeros((max_n,) + per_object_evidence.shape[1:], dtype=per_object_evidence.dtype)
            pad_ev[:n_real] = per_object_evidence
            pad_mask = np.zeros((coverage_pool_mask.shape[0], max_n), dtype=bool)
            pad_mask[:, :n_real] = coverage_pool_mask
            example_dict['coverage_pool_object_xy'] = pad_xy
            example_dict['coverage_pool_object_evidence'] = pad_ev
            example_dict['coverage_pool_mask'] = pad_mask
            example_dict['coverage_pool_n_real'] = n_real
            if per_object_evidence_multifield is not None:
                pad_mf = np.zeros((max_n,) + per_object_evidence_multifield.shape[1:], dtype=per_object_evidence_multifield.dtype)
                pad_mf[:n_real] = per_object_evidence_multifield
                example_dict['coverage_pool_object_evidence_multifield'] = pad_mf
        if scene_spec is not None:
            example_dict.update({
                'k_unique': int(scene_spec['k_unique']),
                'unique_shapes': np.array(scene_spec['unique_shapes'], dtype=np.int64),
                'counts_per_unique_shape': np.array(scene_spec['counts'], dtype=np.int64),
                'curriculum_name': scene_spec['curriculum_name'],
                'dataset_split': scene_spec['dataset_split'],
            })
        return example_dict

    def generate_dataset(self, config):
        """Fill data frame with toy examples."""
        # numbers = np.arange(num_range[0], num_range[1] + 1)
        numbers = np.array(config.n_total_values_list)
        n_examples = config.size
        n_repeat = np.ceil(n_examples/len(numbers)).astype(int)
        nums = np.tile(numbers[::-1], n_repeat)
        if 'distract012' in config.challenge:
            n_distractor_set = [2, 1, 0]
            # n_distractor_set = [3, 2, 1]
            n_repeat_d = np.ceil(n_examples/len(n_distractor_set)).astype(int)
            n_distract = np.repeat(n_distractor_set, n_repeat_d)
            n_unique = np.empty_like(nums) * np.nan
        elif 'distract123' in config.challenge:
            n_distractor_set = [3, 2, 1]
            n_repeat_d = np.ceil(n_examples/len(n_distractor_set)).astype(int)
            n_distract = np.repeat(n_distractor_set, n_repeat_d)
            n_unique = np.empty_like(nums) * np.nan
        elif 'unique' in config.challenge:
            n_distract = np.zeros_like(nums)
            n_unique_set = [1, 2, 3]
            assert config.min_num >= max(n_unique_set)
            n_repeat_u = np.ceil(n_examples/len(n_unique_set)).astype(int)
            n_unique = np.repeat(n_unique_set, n_repeat_u)
        elif config.challenge != '':
            print(f'Challenge {config.challenge} not implemented. Exiting.')
            exit()
        else:
            n_distract = np.zeros_like(nums)
            n_unique = np.empty_like(nums) * np.nan


        pair_group_size = getattr(config, 'pair_group_size', 2)

        if getattr(config, 'curriculum_cfg', None) is not None:
            data = []
            for i in tqdm(range(n_examples)):
                scene_spec = self.sample_curriculum_scene_spec(config)
                example = self.generate_one_example(
                    scene_spec['total_count'],
                    n_distract[i],
                    n_unique[i],
                    config,
                    scene_spec=scene_spec,
                )
                data.append(example)
        elif getattr(config, 'pair_split', None):
            # --- Decide which label we're balancing ---
            if config.task_type == 'min':
                label_key = 'numerosity_min'
                label_range = set()
                for n in range(config.min_num, config.max_num + 1):
                    max_min = max(1, n // max(1, pair_group_size))
                    half = n // 2
                    for m in range(1, half + 1):
                        if n % 2 == 0 and m == half:  # skip equal split when forbidden
                            continue
                        if m > max_min:
                            continue
                        label_range.add(m)
                # print(label_range)
            elif config.task_type == 'max':
                label_key = 'numerosity_max'
                label_range = set()
                for n in range(config.min_num, config.max_num + 1):
                    max_max = n - max(0, pair_group_size - 1)
                    half = n // 2
                    for m in range(1, half + 1):
                        if n % 2 == 0 and m == half:
                            continue
                        candidate = n - m
                        if candidate > max_max:
                            continue
                        label_range.add(candidate)
                # print(label_range)

            # Per-label quota
            label_target = ceil(config.size / len(label_range))
            print(label_range)
            print(label_target)
            label_counts = defaultdict(int)

            # --- Prepare pairs ---
            pair_schedule = None
            pair_target = None
            if getattr(config, 'allowed_pairs', None):
                # List of allowed pairs
                P = [tuple(sorted(p)) for p in config.allowed_pairs]
                #pair_schedule = P * (config.size // len(P)) + P[: config.size % len(P)]
                repeats = n_examples // len(P)
                rem = n_examples % len(P)
                # Shuffled list that repeats each allowed pair enough times to cover the dataset size
                pair_schedule = P * repeats + random.sample(P, rem) if rem > 0 else P * repeats
                # print('pair_schedule', pair_schedule)
                random.shuffle(pair_schedule)
                # Per-pair quota
                pair_target = ceil(config.size / len(P))
                # print('pair_target', pair_target)
            pair_counts = defaultdict(int)


            label_list = sorted(label_range)
            per_label_target = ceil(config.size / len(label_list))
            desired_labels = []
            for lbl in label_list:
                desired_labels.extend([lbl] * per_label_target)
            desired_labels = desired_labels[:config.size]
            print('Desired labels:', desired_labels)
            random.shuffle(desired_labels)

            data = []
            i = 0
            label_counts = defaultdict(int)
            max_attempts_per_label = getattr(config, 'max_label_retries', 1000)

            for lbl in desired_labels:
                attempts = 0
                while attempts < max_attempts_per_label:
                    idx = i % len(nums)
                    chosen_pair = pair_schedule[i % len(pair_schedule)] if pair_schedule else None
                    example = self.generate_one_example(nums[idx], n_distract[idx],
                                                        n_unique[idx], config, chosen_pair)
                    attempts += 1
                    i += 1

                    if example.get(label_key) != lbl:
                        continue
                    if chosen_pair and pair_counts[chosen_pair] >= pair_target:
                        continue

                    label_counts[lbl] += 1
                    if chosen_pair:
                        pair_counts[chosen_pair] += 1
                    data.append(example)
                    break
                else:
                    # couldn't get this label; append the best we have (relax constraint) or log a warning
                    print(f"Warning: could not fill label {lbl} after {max_attempts_per_label} attempts.")


            # # --- Generate balanced examples ---
            # pair_schedule_len = len(pair_schedule) if pair_schedule else 0
            # data = []
            # i = 0
            # while len(data) < config.size:
            #     idx = i % len(nums)     
            #     if pair_schedule:
            #         pair_idx = i % pair_schedule_len
            #         chosen_pair = pair_schedule[pair_idx]
            #     else:
            #         chosen_pair = None                
            #     example = self.generate_one_example(nums[idx], n_distract[idx],
            #                                         n_unique[idx], config, chosen_pair)

            #     # Rejects any example whose label isn’t in the allowable range
            #     lbl = example.get(label_key, None)
            #     if lbl not in label_range:
            #         i += 1
            #         continue

            #     # If the label already hit label_target, skip it
            #     if label_counts[lbl] >= label_target:
            #         # print(f'Skipping label {lbl} at count {label_counts[lbl]}')
            #         i += 1
            #         continue

            #     # If the pair already hit pair_target, skip it
            #     if chosen_pair and pair_counts[chosen_pair] >= pair_target:
            #         i += 1
            #         continue

            #     label_counts[lbl] += 1
            #     if chosen_pair:
            #         pair_counts[chosen_pair] += 1
            #     data.append(example)
            #     i += 1

        # print(label_counts)

        # # build a schedule of pairs so each pair appears at least once
        # pair_schedule = None
        # if getattr(config, 'allowed_pairs', None):
        #     P = [tuple(sorted(p)) for p in config.allowed_pairs]
        #     # ensure at least one sample per pair, then fill the rest randomly
        #     repeats = n_examples // len(P)
        #     rem = n_examples % len(P)
        #     pair_schedule = P * repeats + random.sample(P, rem) if rem > 0 else P * repeats
        #     random.shuffle(pair_schedule)  # randomize order while preserving coverage

        # # data = [self.generate_one_example(nums[i], n_distract[i], n_unique[i], config) for i in range(n_examples)]
        # data = []
        # for i in tqdm(range(n_examples)):
        #     # if not i % 10:
        #         # print(f'Generating info for image {i}', end='\r')
        #     chosen_pair = pair_schedule[i] if pair_schedule is not None else None
        #     example = self.generate_one_example(nums[i], n_distract[i], n_unique[i], config, chosen_pair)
        #     data.append(example)
        # # data = [generate_one_example(nums[i], noise_level, pass_count_range, num_range, shapes_set, n_shapes, same) for i in range(n_examples)]

        else:
            data = []
            for i in tqdm(range(n_examples)):
                # if not i % 10:
                    # print(f'Generating info for image {i}', end='\r')
                example = self.generate_one_example(nums[i], n_distract[i], n_unique[i], config)
                data.append(example)
        df = pd.DataFrame(data)
        return df
    
    def pandas_to_xr(self, df):
        """Convert pandas DataFrame to Xarray Dataset."""
        n_locations = len(df.locations[0])
        def get_stackable_shape_map(shape_map):
            stackable = np.zeros((n_locations,))
            for key in shape_map.keys():
                stackable[key] = shape_map[key]
            return stackable
        
        ds = xr.Dataset(
            {
                "glimpse_coords_1x1": (["image", "glimpse", "coordinate"], np.stack(df['glimpse_coords_1x1'].to_numpy())),
                "symbolic_shape": (["image", "glimpse", "character"], np.stack(df['symbolic_shape'].to_numpy())),
                'numerosity_target': (["image"], np.stack(df['numerosity_target'].to_numpy())),
                'numerosity_dist': (["image"], np.stack(df['numerosity_dist'].to_numpy())),
                'numerosity_min': (["image"], np.stack(df['numerosity_min'].to_numpy())),
                'numerosity_max': (["image"], np.stack(df['numerosity_max'].to_numpy())),
                'num_unique': (["image"], np.stack(df['num_unique'].to_numpy())),
                'glimpse_shape_onehot': (["image", "glimpse", "shape"], np.stack(df['glimpse_shape_onehot'].to_numpy())),
                # 'num_min': (["image"], np.stack(df['num_min'].to_numpy())),
                # 'predicted_num': (["image"], np.stack(df['predicted_num'].to_numpy())),
                'locations': (["image", "slot"], np.stack(df['locations'].to_numpy())),
                'locations_class_index': (["image", "slot"], np.stack(df['locations_class_index'].to_numpy())),
                'locations_class_min': (["image", "slot"], np.stack(df['locations_class_min'].to_numpy())),
                'locations_class_max': (["image", "slot"], np.stack(df['locations_class_max'].to_numpy())),
                'locations_count': (["image", "slot"], np.stack(df['locations_count'].to_numpy())),
                'locations_distract': (["image", "slot"], np.stack(df['locations_distract'].to_numpy())),
                'object_coords': (["image", "glimpse", "coordinates"], np.stack(df['object_coords'].to_numpy())),
                'shape_map': (["image", "slot"], np.stack(df['shape_map'].apply(get_stackable_shape_map))),
                # 'pass_count': (["image"], np.stack(df['pass_count'].to_numpy())),
                # 'unresolved_ambiguity': (["image"], np.stack(df['unresolved_ambiguity'].to_numpy())),
                # 'special_xy': (["image"], np.stack(df['special_xy'].to_numpy())),
                # 'special_shape': (["image"], np.stack(df['special_shape'].to_numpy())),
                # 'lower_bound': (["image"], np.stack(df['lower_bound'].to_numpy())),
                # 'upper_bound': (["image"], np.stack(df['upper_bound'].to_numpy())),
                # 'min_shape': (["image"], np.stack(df['min_shape'].to_numpy())),
                # 'initial_candidates': (["image"], df['initial_candidates']),
                # 'initial_filled_locations': (["image"], df['initial_filled_locations']),
                'shape_hist': (["image", "character"], np.stack(df['shape_hist'].to_numpy())),
                'shape_counts': (["image", "character"], np.stack(df['shape_counts'].to_numpy())),
                # "pixel_topleft": self.pixel_topleft,
                # "possible_centroids": self.possible_centroids,
                # "map_scale_pixel": self.map_scale_pixel,
                # "centroid_array": self.centroid_array
            },
            coords={
                "image": range(len(df)),
                "glimpse": range(self.n_glimpses),
                "coordinate": ["x", "y"],
                "character": range(25),
                "slot": range(n_locations)
            },
            attrs={
                "char_width": self.char_width,
                "char_height": self.char_height,
                "grid": self.grid,
                "pixel_height": self.pixel_height, # without border
                "pixel_width": self.pixel_width, # without border
                "image_height": self.image_height,
                "image_width": self.image_width,
            }
        )
        if 'k_unique' in df.columns:
            ds['k_unique'] = (["image"], np.stack(df['k_unique'].to_numpy()))
        if 'n_real_glimpses' in df.columns:
            # --timesteps=variable: the real (pre-padding) glimpse count per image, so trainers.py
            # can read the map out at the true stopping point instead of always the last step
            # (which --timesteps=fixed leaves equal to n_glimpses-1 for every image, a no-op there).
            ds['n_real_glimpses'] = (["image"], np.stack(df['n_real_glimpses'].to_numpy()).astype(np.int64))
        if 'symbolic_shape_multifield' in df.columns:
            # New 'field' dim (not a reuse of 'character') -- multi-field evidence is
            # (n_fields, n_shapes) per glimpse, flattened to n_fields*n_shapes by
            # calculate_proximity_multifield, reshaped back here for clarity downstream.
            n_fields_ = multifield_coverage.n_fields(self.multifield_cfg)
            mf = np.stack(df['symbolic_shape_multifield'].to_numpy())  # (image, glimpse, n_fields*25)
            mf = mf.reshape(mf.shape[0], mf.shape[1], n_fields_, 25)
            ds['symbolic_shape_multifield'] = (["image", "glimpse", "field", "character"], mf)
            ds = ds.assign_coords(field=range(n_fields_))
        if 'coverage_pool_mask' in df.columns:
            # --coverage=partial: n_sets independently-drawn recoverable exclusion sets (coverage_
            # pool_mask) plus every real object's own glimpse evidence (coverage_pool_object_*),
            # computed once per scene -- not a few fully-baked fixation sequences. loaders.py's
            # on-the-fly sampler picks a set and draws fresh order/length from it on every access.
            # 'object' dim padded to n_glimpses for uniform storage; coverage_pool_n_real marks the
            # valid prefix. glimpse_coords_scaled-style scaling applied directly here (scene-
            # independent transform, see _scale_glimpse_coords) rather than per-image downstream.
            oxy = np.stack(df['coverage_pool_object_xy'].to_numpy())  # (image, object, 2)
            ds['coverage_pool_object_xy'] = (["image", "object", "coordinate"], oxy)
            ds['coverage_pool_object_xy_scaled'] = (
                ["image", "object", "coordinate"], self._scale_glimpse_coords(oxy)
            )
            ds = ds.assign_coords(object=range(oxy.shape[1]))
            ev = np.stack(df['coverage_pool_object_evidence'].to_numpy())  # (image, object, character)
            ds['coverage_pool_object_evidence'] = (["image", "object", "character"], ev)
            if 'coverage_pool_object_evidence_multifield' in df.columns:
                n_fields_ = multifield_coverage.n_fields(self.multifield_cfg)
                mf = np.stack(df['coverage_pool_object_evidence_multifield'].to_numpy())  # (image, object, n_fields*25)
                mf = mf.reshape(mf.shape[0], mf.shape[1], n_fields_, 25)
                ds['coverage_pool_object_evidence_multifield'] = (["image", "object", "field", "character"], mf)
            mask = np.stack(df['coverage_pool_mask'].to_numpy())  # (image, set, object)
            ds['coverage_pool_mask'] = (["image", "set", "object"], mask)
            ds = ds.assign_coords(set=range(mask.shape[1]))
            ds['coverage_pool_n_real'] = (["image"], np.stack(df['coverage_pool_n_real'].to_numpy()).astype(np.int64))
        return ds

    def _scale_glimpse_coords(self, coords_1x1):
        """1x1 -> pixel -> [0,1]-scaled glimpse coordinates, the same transform
        add_logpolar_glimpses_xr applies per image (glimpse_coords_image/glimpse_coords_scaled),
        minus the --transform random-rotation branch (unused in this project's own pipelines).
        Scene-independent (only self.border/pixel_height/pixel_width), so safe to vectorize over
        any leading batch shape, e.g. (image, resample, glimpse, 2)."""
        half_glim = self.border // 2
        image_size_nobord = np.array([self.pixel_height, self.pixel_width])
        imsize_wbord = image_size_nobord + self.border
        coords_image = np.round(coords_1x1 * image_size_nobord[::-1] + half_glim)
        return coords_image / imsize_wbord[::-1]

    def get_solarized_noise(self, image, fg_lum, bg_lum):
        """Sample bg and fg luminances from distributions.

        Args:
            image (array): image template of just zeros and ones
            fg_lum (float): foregound luminance value
            bg_lum (float): backgound luminance value

        Returns:
            array: solarized image. zeros mapped to bg lum, ones mapped to fg lum
        """

        dict = {0: bg_lum, 1: fg_lum}
        # dict = {0: np.random.normal(loc=bg_lum, scale=0.1), 1: np.random.normal(loc=fg_lum, scale=0.1)}
        solarized = np.vectorize(dict.get)(image)
        if self.conf.transform:
            scale = np.random.choice([0.01, 0.02, 0.03, 0.04, 0.05]) # for the supplemental analysis with more diverse images
        else:
            scale = 0.05 # for the main experiments, 
        noised = np.vectorize(np.random.normal)(loc=solarized, scale=scale)
        noised = np.float32(noised)
        return noised
    
    def sample_from_smooth_map(self, smooth_map, inhibition=False):
        dist = smooth_map
        dist = nn.functional.relu(dist).squeeze().detach().numpy()
        dist = dist/dist.sum()

        # Create a flat copy of the array
        flat = dist.flatten()

        # Then, sample an index from the 1D array with the
        # probability distribution from the original array
        n_samples = self.n_glimpses
        if inhibition:
            human_like_glimpse_coords = []
            
            for sample in range(n_samples):
                sample_index = np.random.choice(a=flat.size, p=flat, size=1)
                adjusted_index = np.unravel_index(sample_index, dist.shape)
                human_like_glimpse_coords.extend(adjusted_index)
                # Inhibit location of selected fixation
                inhibitory = np.zeros_like(dist)
                inhibitory[adjusted_index[0], adjusted_index[1]] = -1

        else:
            # If not implementing inhibition of return, then can take all samples at once
            sample_index = np.random.choice(a=flat.size, p=flat, size=n_samples)

            # Take this index and adjust it so it matches the original array
            adjusted_index = [np.unravel_index(index, dist.shape) for index in sample_index]
            human_like_glimpse_coords = [[np.float32(x/self.image_height), np.float32(y/self.image_height)] for y, x in adjusted_index]
            
        

        return human_like_glimpse_coords

    def add_logpolar_glimpses_xr(self, data_pd, conf):
        print('\n Adding logpolar glimpses...')
        if conf.policy == 'humanlike':
            # Load generative model of human fixations
            fix_dir = '/home/jessica/Dropbox/saccades/eye_tracking/'
            fixator  = torch.load(fix_dir + 'noconv_onlypretrain_drop50_mse_20eps20230915-17.56.42.pt')  #'sparse0.01_fixator_20230913-14.24.33.pt')
            fixator = fixator.to('cpu')
        
        # Convert to xarray
        data = self.pandas_to_xr(data_pd)
        chars = get_alphabet_5x5() if conf.transform else get_alphabet() # I use the 5x5 version when applying transformations to get square images
            
        lums = conf.luminances
        half_glim = self.border//2
        n_images = len(data.image)
        image_size_nobord = [self.pixel_height, self.pixel_width]
        imsize_wbord = [self.pixel_height+self.border, self.pixel_width+self.border]
        data['glimpse_coords_image'] = (("image", "glimpse", "coordinate"), np.empty((n_images, self.n_glimpses, 2), dtype=np.float32))
        data['glimpse_coords_scaled'] = (("image", "glimpse", "coordinate"), np.empty((n_images, self.n_glimpses, 2), dtype=np.float32))
        data['glimpse_coords_humanlike'] = (("image", "glimpse", "coordinate"), np.empty((n_images, self.n_glimpses, 2), dtype=np.float32))
        data['symbolic_shape_humanlike'] = (("image", "glimpse", "character"), np.empty((n_images, self.n_glimpses, self.n_shapes), dtype=np.float32))

        data['luminances'] = (("image", "ground"), np.empty((n_images, 2)))
        data['noised_image'] = (("image", "row", "column"), np.empty((n_images, self.image_height, self.image_width), dtype=np.float32))
        data['centre_fixation'] =(("image", "row", "column"), np.empty((n_images, self.image_height, self.image_width), dtype=np.float32))
        data['logpolar_pixels'] = (("image", "glimpse", "row", "column"), np.empty((n_images, self.n_glimpses, self.image_height, self.image_width), dtype=np.float32))
            
        data_pd['target_coords_scaled'] = np.empty((n_images, 0)).tolist()
        data_pd['target_coords_image'] = np.empty((n_images, 0)).tolist()
        data_pd['distract_coords_scaled'] = np.empty((n_images, 0)).tolist()
        data_pd['transform'] = 'none'

        for i in tqdm(range(n_images)):
            # if not i % 10:
            #     print(f'Synthesizing image {i}', end='\r')
            row_pd = data_pd.iloc[i]
            row = data.isel(image=i)
            
            # PREPARE IMAGE
            # Get coordinates of items
            slots =  np.where(row.locations.values)[0]
            object_xy_coords = self.centroid_array[slots]

            object_pixel_coords = [self.map_scale_pixel[tuple(xy)] for xy in object_xy_coords] # Where to insert letters
            # Shape indices for the objects
            object_shapes = [row_pd['shape_map'][obj] for obj in slots]

            # Insert the specified shapes into the image at the specified locations
            image = np.zeros(image_size_nobord, dtype=np.float32)
            for shape_idx, (x,y) in zip(object_shapes, object_pixel_coords):
                image[y:y+self.char_height:, x:x+self.char_width] = chars[shape_idx]

            # Add small border to image (3 pixels on all sides)
            image_wbord = np.zeros(imsize_wbord, dtype=np.float32)
            image_wbord[half_glim:-half_glim,half_glim:-half_glim] = image
            # Solarize and add Gaussian noise to image
            fg, bg = np.random.choice(lums, size=2, replace=False)
            # ensure that the difference between the foreground and background
            # is at least 0.2, which is the smallest difference in the test sets
            if conf.constant_contrast:
                while not isclose(abs(fg - bg), 0.3):
                    fg, bg = np.random.choice(lums, size=2, replace=False)
            else: 
                while abs(fg - bg) < 0.2:
                    fg, bg = np.random.choice(lums, size=2, replace=False)
            # data.at[i, 'luminances'] = [fg, bg]
            data['luminances'].loc[dict(image=i)] = [fg, bg]
            noised = self.get_solarized_noise(image_wbord, fg, bg)
            # data.at[i, 'noised_image'] = noised
            # data['noised_image'].loc[dict(image=i)] = noised
            
            # PREPARE COORDINATES
            # Get target and distractor coordinates in the same scaled frame of
            # reference as the glimpse coords. Important for analysis of
            # activations and eye tracking.
            target_slots = np.where(row_pd['locations_count'])[0]
            target_coords_1x1 = self.centroid_array[target_slots]
            # target_coords_image = (target_coords_1x1 * image_size_nobord[::-1]) + half_glim
            target_coords_image = np.array([self.map_scale_pixel[tuple(xy)]for xy in target_coords_1x1]) + half_glim

            half_width = np.floor(self.char_width/2)
            half_height = np.floor(self.char_height/2)

            target_coords_image = target_coords_image + [half_width, half_height]
            target_coords_scaled = target_coords_image/imsize_wbord[::-1]
            # test = target_coords_scaled
            # test[:, 0] = utils.mirror(test[:, 0])
            # test[:, 0] = utils.mirror(test[:, 0])
            # test*imsize_wbord[::-1]

            distract_slots = np.where(row_pd['locations_distract'])[0]
            if len(distract_slots) > 0:
                distract_coords_1x1 = self.centroid_array[distract_slots]
                # distract_coords_image = (distract_coords_1x1 * image_size_nobord[::-1]) + half_glim
                distract_coords_image = np.array([self.map_scale_pixel[tuple(xy)]for xy in distract_coords_1x1]) + half_glim
                # distract_coords_image = distract_coords_image + [(self.char_width/2) - 0.5, (self.char_height/2) - 0.5]
                distract_coords_image = distract_coords_image + [(half_width), (half_height)]
                distract_coords_scaled = distract_coords_image/imsize_wbord[::-1]
                # data_pd.at[i, 'distract_coords_scaled'] = distract_coords_scaled
                
            # Convert 1x1 glimpse coordinates of glimpse and locations to pixel 
            # coordinates and scale between 0 and 1 (because of image border)
            glimpse_coords_1x1 = row.glimpse_coords_1x1.values.copy()
            glimpse_coords_image = np.multiply(glimpse_coords_1x1, image_size_nobord[::-1]) + half_glim
            glimpse_coords_image = np.round(glimpse_coords_image).astype(int)
            # data.at[i, 'glimpse_coords'] = glimpse_coords
            # data['glimpse_coords_image'].loc[dict(image=i)] = glimpse_coords_image
            # data['glimpse_coords_scaled'].loc[dict(image=i)] = np.divide(glimpse_coords_image, imsize_wbord[::-1])
            
            # PREPARE GLIMPSE CONTENTS

            # Warp noised image to generate log-polar glimpses
            if conf.transform:
                
                transforms = {0:'none', 1:'transpose', 2:'mirrorx', 3:'mirrory', 4:'mirrorxandy', 5:'transpose+mirrorx', 6:'transpose+mirrory', 7:'transpose+mirrorxandy'}
                # Testing transforms are applied correctly
                # fig, axs = plt.subplots(8, 2, figsize=[20,20])
                # height, width = imsize_wbord
                # noised.shape
                # axs[0, 0].matshow(noised)
                # axs[0, 0].set_title('Original')
                # axs[0, 1].matshow(data['locations'].loc[dict(image=i)].data.reshape(6,6).T,)
                # axs[0, 0].scatter(target_coords_scaled[:, 0]*width, target_coords_scaled[:, 1]*height)
                # for trans_no, title in transforms.items():
                    
                #     axs[trans_no, 0].matshow(utils.apply_image_transform(noised, trans_no))
                #     axs[trans_no, 0].set_title(title)
                #     axs[trans_no, 1].matshow(np.array(utils.apply_slot_transform(data['locations'].loc[dict(image=i)].data, trans_no)).reshape(6,6).T)
                #     target_coords = utils.apply_coords_transform(target_coords_scaled, trans_no, pixels=[width, height])
                #     axs[trans_no, 0].scatter(target_coords[:, 0]*width, target_coords[:, 1]*height)
                # plt.tight_layout()
                # plt.savefig('test_augmentations.png')
                # import pdb; pdb.set_trace()


                # choose which transform to apply 0=none, 1=transpose, 2=mirrorx, 3=mirrory, 4=mirrorxandy, 5=transpose+mirrorx, 6=transpose+mirrory, 7=transpose+mirrorxandy
                transform = np.random.choice(8)
                data_pd.at[i, 'transform'] = transforms[transform]
                # lp_glimpses = [utils.apply_image_transform(glimpse, transform) for glimpse in lp_glimpses] # This was stupid, obviously wrong
                noised = utils.apply_image_transform(noised, transform)
                target_coords_scaled = utils.apply_coords_transform(target_coords_scaled, transform, pixels=[self.image_width, self.image_height])
                target_coords_image = utils.apply_coords_transform(target_coords_image, transform, pixels=[self.image_width, self.image_height], length=[self.image_width, self.image_height])
                if len(distract_slots) > 0:
                    distract_coords_scaled = utils.apply_coords_transform(distract_coords_scaled, transform, pixels=[self.image_width, self.image_height])
                    data_pd.at[i, 'distract_coords_scaled'] = distract_coords_scaled
                glimpse_coords_image = utils.apply_coords_transform(glimpse_coords_image, transform, length=[self.image_width, self.image_height], pixels=[self.image_width, self.image_height])
                # data['glimpse_coords_scaled'].loc[dict(image=i)] = utils.apply_coords_transform(data['glimpse_coords_scaled'].loc[dict(image=i)].data, transform, pixels=[self.image_width, self.image_height])
                # data['glimpse_coords_image'].loc[dict(image=i)] = utils.apply_coords_transform(data['glimpse_coords_image'].loc[dict(image=i)].data, transform, length=[self.image_width, self.image_height], pixels=[self.image_width, self.image_height])

                data['locations'].loc[dict(image=i)] = utils.apply_slot_transform(data['locations'].loc[dict(image=i)].data, transform)
                data['locations_count'].loc[dict(image=i)] = utils.apply_slot_transform(data['locations_count'].loc[dict(image=i)].data, transform)
                data['locations_distract'].loc[dict(image=i)] = utils.apply_slot_transform(data['locations_distract'].loc[dict(image=i)].data, transform)
    
            # data.at[i, 'logpolar_pixels'] = lp_glimpses
            lp_glimpses = [warp_polar(noised, scaling=conf.scaling, output_shape=imsize_wbord, center=(y, x), mode='edge') for x, y in glimpse_coords_image]
            data['glimpse_coords_image'].loc[dict(image=i)] = glimpse_coords_image
            data['glimpse_coords_scaled'].loc[dict(image=i)] = np.divide(glimpse_coords_image, imsize_wbord[::-1])
            data['noised_image'].loc[dict(image=i)] = noised
            data['logpolar_pixels'].loc[dict(image=i)] = lp_glimpses
            data_pd.at[i, 'target_coords_scaled'] = target_coords_scaled
            data_pd.at[i, 'target_coords_image'] = target_coords_image
            
            # Fixed gaze at the centre
            centre = [size//2 for size in imsize_wbord]
            fixation = warp_polar(noised, scaling='log', output_shape=imsize_wbord, center=centre, mode='edge')  # rows, cols
            # data.at[i, 'centre_fixation'] = fixation
            data['centre_fixation'].loc[dict(image=i)] = fixation

        return data, data_pd
    
    
def process_args(conf):
    """Set global variables and convert strings to ints."""
    if conf.shapes[0].isnumeric():
        conf.shapes = [int(i) for i in conf.shapes]
    elif conf.shapes[0].isalpha():
        letter_map = {'A':0, 'B':1, 'C':2, 'D':3, 'E':4, 'F':5, 'G':6, 'H':7, 'I':8,
                      'J':9, 'K':10, 'N':11, 'O':12, 'P':13, 'R':14, 'S':15,
                      'U':16, 'Z':17}
        conf.shapes = [letter_map[i] for i in conf.shapes]
    return conf

def main():
    parser = argparse.ArgumentParser(description='PyTorch network settings')
    parser.add_argument('--min_pass', type=int, default=0)
    parser.add_argument('--max_pass', type=int, default=6)
    parser.add_argument('--min_num', type=int, default=2)
    parser.add_argument('--max_num', type=int, default=7)
    parser.add_argument('--shapes', type=list, default=[0, 1, 2, 3, 5, 6, 7, 8])
    parser.add_argument('--noise_level', type=float, default=0.9)
    parser.add_argument('--size', type=int, default=100)
    parser.add_argument('--n_shapes', type=int, default=10, help='How many shapes to the relevant training and test sets span?')
    parser.add_argument('--same', action='store_true', default=False)
    parser.add_argument('--distinctive', type=float, default=0, help='How distinctive should items within a single image be? 0 means all the same shape, 1 means as distinctive as possible, 0.3 and 0.6 in between.')
    parser.add_argument('--distinctive_k_values', nargs='*', type=int, default=None,
        help='If set, overrides --distinctive: for each scene, randomly pick a K (number of '
             'distinct shape classes) from this list -- restricted to K < num_objects, since the '
             'not-all-equal assignment has no solution when K == num_objects -- then assign shapes '
             'from a random K-sized subset of --shapes using the not-all-equal routine. Lets CNN '
             'pretraining data match a curriculum preset\'s shape-class diversity (e.g. 2 3 4 5 6 7 '
             'for the "2to7" preset) without using the curriculum train/test combo-holdout '
             'machinery -- stays i.i.d., no generalization split.')
    parser.add_argument('--unique_class_counts', action='store_true', default=False,
    help='If set, ensures each class has a unique count of targets in each image')
    # parser.add_argument('--unique_max_class_counts', action='store_true', default=False,
    # help='If set, ensures only the max class count is unique in each image')
    parser.add_argument('--not_all_equal_class_counts', action='store_true', default=False,
    help='If set, forbids all classes from having the same count in each image')
    parser.add_argument('--fixed_background_shape', type=int, default=2)
    parser.add_argument('--fixed_background', action='store_true', default=False)
    # --distinctive would replace --same
    parser.add_argument('--grid', type=int, default=6)
    # parser.add_argument('--distract', action='store_true', default=False)
    # parser.add_argument('--distract_corner', action='store_true', default=False)
    # parser.add_argument('--random', action='store_true', default=False)
    parser.add_argument('--task_type', type=str, default='min')
    parser.add_argument('--challenge', type=str, default='')
    parser.add_argument('--policy', type=str, default='cheat+jitter')
    parser.add_argument('--luminances', nargs='*', type=float, default=[0, 0.5, 1], help='at least two values between 0 and 1')
    parser.add_argument('--solarize', action='store_true', default=False)
    parser.add_argument('--no_glimpse', action='store_true', default=False)
    parser.add_argument('--polar', action='store_true', default=False)
    parser.add_argument('--scaling', type=str, default='log')
    parser.add_argument('--constant_contrast', action='store_true', default=False)
    parser.add_argument('--truncate', action='store_true', default=False)
    parser.add_argument('--logscale', action='store_true', default=False)
    parser.add_argument('--what_symbolic_radius', type=float, default=None,
        help='Max distance (in the 1x1 scene coordinate space) within which an object '
             'contributes evidence to a glimpse\'s symbolic "what" vector. None (default) '
             'falls back to the legacy noise_level-derived radius (~0.22 at noise_level=0.74, '
             'a tight ~1-ring-neighbor radius on a 6x6 grid). ~0.665 matches the small '
             'model\'s radius expressed as a fraction of slot spacing (~4.15 slot-widths).')
    parser.add_argument('--revisit_with_replacement', action='store_true', default=False,
        help='After the guaranteed first-pass glimpse at every object, sample any remaining '
             'glimpses i.i.d. with replacement from all objects, matching the small model\'s '
             'sample_loc_sequence_cover_all_occupied. Default (off) keeps the legacy behavior '
             'of tiling full shuffled repeats of all objects and truncating to n_glimpses.')
    parser.add_argument('--symbolic_target_format', type=str, default='flat', choices=['flat', 'multifield'],
        help="'flat' (default): one evidence score per shape class per glimpse (calculate_proximity, "
             "unchanged). 'multifield': a 25-field (fovea + 3 rings x 8 sectors) log-polar evidence "
             "code per glimpse, each field getting its own per-shape-class score (multifield_coverage."
             "multifield_evidence) -- saved as a new 'symbolic_shape_multifield' dataset field "
             "alongside the existing flat 'symbolic_shape', so generating with this flag does not "
             "remove the flat target.")
    parser.add_argument('--coverage', type=str, default='full', choices=['full', 'partial'],
        help="'full' (default): every object in a scene gets at least one glimpse (current/legacy "
             "behavior, unchanged). 'partial': up to --coverage_f_max fraction of a scene's objects "
             "are deliberately never fixated -- but only an exclusion set the MILP-based ideal "
             "observer (multifield_coverage.maximal_recoverable_sets) confirms is still recoverable "
             "from the peripheral evidence of the other objects' glimpses. The recoverability check "
             "matches --symbolic_target_format: under 'multifield' it checks the dual (sparse + full "
             "25-field) multi-field kernel; under 'flat' it checks the single pooled kernel "
             "calculate_proximity actually uses (self._pooled_kernel_table) -- so exclusions are "
             "never decided under a richer sense than the one the model actually receives.")
    parser.add_argument('--coverage_f_max', type=float, default=0.5,
        help="Only used when --coverage=partial. Upper bound on the fraction of a scene's objects "
             "that may be excluded: each scene draws its own f ~ U(0, f_max), then "
             "k_target = min(round(f * numerosity), numerosity - 1); the exclusion set is grown "
             "greedily up to k_target (recoverability permitting), so the training distribution "
             "spans everywhere from near-full coverage up to f_max, not always the hardest case.")
    parser.add_argument('--coverage_tol', type=float, default=0.2,
        help="Only used when --coverage=partial. Recoverability tolerance (raw multifield evidence "
             "units, 0-1 per field) the ideal observer allows before two maps are distinguishable.")
    parser.add_argument('--coverage_resamples', type=int, default=1,
        help="Only used when --coverage=partial. n_sets: how many independently-drawn recoverable "
             "exclusion sets to precompute per scene (matching the reference's own pool size, e.g. "
             "3). Only the exclusion SET is precomputed -- its own random fraction f ~ U(0, "
             "coverage_f_max) drawn per set; the glimpse order and --timesteps=variable length are "
             "NOT baked in at all, loaders.py's CoveragePoolTensorDataset draws those fresh on "
             "every single access (every epoch), indexing each real object's own precomputed "
             "glimpse evidence -- so nothing beyond the exclusion-set choice is ever repeated "
             "verbatim across epochs.")
    parser.add_argument('--timesteps', type=str, default='fixed', choices=['fixed', 'variable'],
        help="'fixed' (default, legacy): every scene gets the full --n_glimpses sequence. "
             "'variable': per scene, draw rho ~ U(--timesteps_rho_min, n_glimpses / max(train "
             "N)) and build only T = clip(ceil((numerosity - k_excluded) * rho), 1, n_glimpses) "
             "real glimpses (k_excluded = objects dropped by --coverage=partial, 0 under "
             "--coverage=full), padding the remaining n_glimpses - T steps by repeating the last "
             "real glimpse. Repeated padding adds no new evidence, so reading the map at the full "
             "sequence length is equivalent to reading it at T; no loader/trainer changes are "
             "needed to account for the shorter real length.")
    parser.add_argument('--timesteps_rho_min', type=float, default=1.0,
        help="Only used when --timesteps=variable. Lower bound of the per-scene rho draw.")
    # parser.add_argument('--distract', action='store_true', default=False)
    # parser.add_argument('--distract_corner', action='store_true', default=False)
    # parser.add_argument('--random', action='store_true', default=False)
    parser.add_argument('--n_glimpses', type=int, default=12, help='how many glimpses to generate per image')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--transform', action='store_true', default=False, help='Whether to rotate and flip images to diversify')
    parser.add_argument('--pair_split', action='store_true', default=False, help='Use balanced pair split; force exactly two shapes per image from the chosen half')
    parser.add_argument('--pair_group', type=str, default='train', choices=['train','test'], help='Which half of the split to use')
    parser.add_argument('--pair_seed', type=int, default=0, help='Seed for pair split')
    parser.add_argument('--pair_mix_train', type=float, default=0.7,
    help='Fraction of examples drawn from the train-pair list; '
         'the remainder are sampled from the test-pair list.')
    parser.add_argument('--pair_group_size', type=int, default=2,
        help='Number of distinct shapes per image for pair/subset split (k in C(n,k))'
    )
    parser.add_argument('--curriculum', type=str, default='',
        help='Named curriculum preset for per-K combo splits, e.g. 2to7, 246, 357')
    parser.add_argument('--dataset_split', type=str, default='train', choices=['train', 'test'],
        help='Which curriculum split to sample from when curriculum mode is active')
    parser.add_argument('--curriculum_train_ratio', type=float, default=0.5,
        help='Train split ratio for each active K within the selected curriculum preset')
    parser.add_argument('--curriculum_seed', type=int, default=None,
        help='Seed for curriculum combo splitting. Defaults to --seed if omitted')
    parser.add_argument('--n_total_values', nargs='*', type=int, default=None,
        help='Explicit total-count values to sample instead of the inclusive min_num/max_num range. '
             'Used for both train and test unless --train_n_total_values/--test_n_total_values are given.')
    parser.add_argument('--train_n_total_values', nargs='*', type=int, default=None,
        help='Explicit total-count values to sample when --dataset_split train (curriculum mode). '
             'Overrides --n_total_values for the train split.')
    parser.add_argument('--test_n_total_values', nargs='*', type=int, default=None,
        help='Explicit total-count values to sample when --dataset_split test (curriculum mode). '
             'Overrides --n_total_values for the test split. Values also present in the train '
             'split define the "in-range" condition; values absent from it define the "OOD-N" condition.')
    parser.add_argument('--test_condition', type=str, default='',
        choices=['', 'ood_combo_inrange_n', 'ood_combo_ood_n', 'seen_combo_ood_n', 'seen_combo_inrange_n'],
        help='Which named test condition to generate. Required when --curriculum is set and '
             '--dataset_split test. ood_combo_inrange_n: heldout combos x in-range N. '
             'ood_combo_ood_n: heldout combos x OOD N. seen_combo_ood_n: trained combos x OOD N. '
             'seen_combo_inrange_n: trained combos x in-range N (a fresh "validation" sample from '
             'the same distribution as training).')

    conf = parser.parse_args()

    # if conf.pair_split:
    #     labels = conf.shapes
    #     train_pairs_letters, test_pairs_letters = balanced_pair_split(k=len(labels), labels=labels, seed=conf.pair_seed)
    #     conf.allowed_pairs_letters = train_pairs_letters if conf.pair_group == 'train' else test_pairs_letters
    
    if conf.same: # so you can still use this input argument (but the variable is not used later on)
        conf.distinctive = 0

    if conf.distinctive_k_values:
        distinctiveness = f'distinct-{min(conf.distinctive_k_values)}to{max(conf.distinctive_k_values)}'
    elif conf.distinctive == 0:
        distinctiveness = 'same'
    elif conf.distinctive == 0.3:
        distinctiveness = 'distinct-0.3'
    elif conf.distinctive == 0.6:
        distinctiveness = 'distinct-0.6'
    elif conf.distinctive == 1:
        distinctiveness = '' # to be consisting with earlier labeling convention,
    else:
        distinctiveness = ''
    challenge = f'_{conf.challenge}' if conf.challenge != '' else ''
    # solar = 'solarized_' if conf.solarize else ''
    if conf.polar:
        if conf.scaling == 'log':
            transform = 'logpolar_'
        else:
            transform = 'polar_'
    else:
        transform = f'gw{conf.glimpse_wid}_'
    if conf.transform:
        transform += '-rotated'
    shapes = ''.join(conf.shapes)
    if conf.no_glimpse:
        n_glimpses = 'nogl'
    elif conf.n_glimpses is not None:
        n_glimpses = f'{conf.n_glimpses}_'
    else:
        n_glimpses = ''
    policy = conf.policy
    conf = process_args(conf)  # make sure this line is after 'shapes =' above
    trunc = 'trunc' if conf.truncate else ''
    logscale = '_logscale' if conf.logscale else ''
    revisit = '_revisitwr' if getattr(conf, 'revisit_with_replacement', False) else ''
    multifield = '_multifield' if getattr(conf, 'symbolic_target_format', 'flat') == 'multifield' else ''
    coverage = f'_covpartial{conf.coverage_f_max}' if getattr(conf, 'coverage', 'full') == 'partial' else ''
    variable_t = '_varT' if getattr(conf, 'timesteps', 'fixed') == 'variable' else ''
    coverage_resamples = (
        f'_covresamp{conf.coverage_resamples}'
        if getattr(conf, 'coverage', 'full') == 'partial' and getattr(conf, 'coverage_resamples', 1) > 1
        else ''
    )
    conf.task_restrictions = get_task_restrictions(conf.task_type)
    default_n_total_values = (
        [int(v) for v in conf.n_total_values]
        if conf.n_total_values is not None and len(conf.n_total_values) > 0
        else list(range(int(conf.min_num), int(conf.max_num) + 1))
    )
    conf.train_n_total_values_list = (
        [int(v) for v in conf.train_n_total_values]
        if conf.train_n_total_values is not None and len(conf.train_n_total_values) > 0
        else default_n_total_values
    )
    conf.test_n_total_values_list = (
        [int(v) for v in conf.test_n_total_values]
        if conf.test_n_total_values is not None and len(conf.test_n_total_values) > 0
        else default_n_total_values
    )
    conf.n_total_values_list = sorted(set(conf.train_n_total_values_list) | set(conf.test_n_total_values_list))
    if any(v < 1 for v in conf.n_total_values_list):
        raise ValueError("All total-count values must be >= 1")
    # "in-range" test values are also seen during train; "OOD" test values are not.
    conf.inrange_n_values = sorted(v for v in conf.test_n_total_values_list if v in set(conf.train_n_total_values_list))
    conf.ood_n_values = sorted(v for v in conf.test_n_total_values_list if v not in set(conf.train_n_total_values_list))
    conf.curriculum_seed = conf.seed if conf.curriculum_seed is None else conf.curriculum_seed

    if conf.curriculum:
        valid_k_values = []
        max_available_total = max(conf.n_total_values_list)
        for k_val in range(int(conf.task_restrictions["min_k"]), len(conf.shapes) + 1):
            if minimum_total_for_k(conf.task_type, k_val) <= max_available_total:
                valid_k_values.append(k_val)
        conf.curriculum_cfg = resolve_curriculum_preset(
            conf.curriculum,
            valid_k_values=valid_k_values,
            train_ratio=conf.curriculum_train_ratio,
        )
        train_sets, test_sets, split_stats = build_combo_splits_by_k(
            n_objects=len(conf.shapes),
            scene_k_values=conf.curriculum_cfg["eval_k_values"],
            labels=conf.shapes,
            seed=conf.curriculum_seed,
            per_k_train_ratio=conf.curriculum_cfg["split_ratio_by_k"],
            test_only_k_values=conf.curriculum_cfg["test_only_k_values"],
        )
        conf.combo_splits_by_k = {"train": train_sets, "test": test_sets}
        conf.curriculum_split_stats = split_stats
        conf.allowed_pairs = None
        conf.allowed_pairs_letters = None

        # Resolve which combo pool + which total-count values feed this invocation.
        # Train: seen combos, train N values. Test: one of three named OOD conditions,
        # crossing (seen vs heldout combos) with (in-range vs OOD N values).
        if conf.dataset_split == 'train':
            conf.test_condition = ''
            conf.active_n_total_values = conf.train_n_total_values_list
            conf.allowed_combinations_by_k = conf.combo_splits_by_k['train']
        else:
            if not conf.test_condition:
                raise ValueError(
                    "--test_condition is required when --curriculum is set and --dataset_split=test. "
                    "Choose one of: ood_combo_inrange_n, ood_combo_ood_n, seen_combo_ood_n, "
                    "seen_combo_inrange_n"
                )
            if conf.test_condition == 'ood_combo_inrange_n':
                if not conf.inrange_n_values:
                    raise ValueError(
                        "No in-range N values available (test_n_total_values has no overlap with "
                        "train_n_total_values) -- cannot build the 'ood_combo_inrange_n' condition."
                    )
                conf.active_n_total_values = conf.inrange_n_values
                conf.allowed_combinations_by_k = conf.combo_splits_by_k['test']
            elif conf.test_condition == 'ood_combo_ood_n':
                if not conf.ood_n_values:
                    raise ValueError(
                        "No OOD N values available (test_n_total_values has no values outside "
                        "train_n_total_values) -- cannot build the 'ood_combo_ood_n' condition."
                    )
                conf.active_n_total_values = conf.ood_n_values
                conf.allowed_combinations_by_k = conf.combo_splits_by_k['test']
            elif conf.test_condition == 'seen_combo_ood_n':
                if not conf.ood_n_values:
                    raise ValueError(
                        "No OOD N values available (test_n_total_values has no values outside "
                        "train_n_total_values) -- cannot build the 'seen_combo_ood_n' condition."
                    )
                conf.active_n_total_values = conf.ood_n_values
                conf.allowed_combinations_by_k = conf.combo_splits_by_k['train']
            else:  # seen_combo_inrange_n
                if not conf.inrange_n_values:
                    raise ValueError(
                        "No in-range N values available (test_n_total_values has no overlap with "
                        "train_n_total_values) -- cannot build the 'seen_combo_inrange_n' condition."
                    )
                conf.active_n_total_values = conf.inrange_n_values
                conf.allowed_combinations_by_k = conf.combo_splits_by_k['train']
    elif conf.pair_split:
        labels = conf.shapes
        subset_size = conf.pair_group_size
        train_sets_letters, test_sets_letters = balanced_subset_split(labels=labels, subset_size=subset_size, seed=conf.pair_seed)
        conf.allowed_pairs_letters = (
            train_sets_letters if conf.pair_group == 'train' else test_sets_letters
        )
        train_sets, test_sets = balanced_subset_split(labels=labels, subset_size=subset_size, seed=conf.pair_seed)
        # Normalize to tuples of ints
        train_sets = [tuple(sorted(int(x) for x in s)) for s in train_sets]
        test_sets  = [tuple(sorted(int(x) for x in s)) for s in test_sets]
        conf.allowed_pairs = train_sets if conf.pair_group == 'train' else test_sets
        conf.curriculum_cfg = None
    else:
        conf.allowed_pairs = None
        conf.allowed_pairs_letters = None
        conf.curriculum_cfg = None
        conf.allowed_combinations_by_k = None

    # # build the split if requested
    # if conf.pair_split:
    #     labels = conf.shapes
    #     train_pairs, test_pairs = weighted_pair_split(conf.shapes, mix=conf.pair_mix_train, seed=conf.pair_seed)
    #     # (a,b) are actual shape IDs already; normalize tuple order
    #     train_pairs = [tuple(sorted((int(a), int(b)))) for a,b in train_pairs]
    #     test_pairs  = [tuple(sorted((int(a), int(b)))) for a,b in test_pairs]
    #     conf.allowed_pairs = train_pairs if conf.pair_group == 'train' else test_pairs
    #     print(f'Using {len(conf.allowed_pairs)} allowed pairs for {conf.pair_group} split:')
    # else:
    #     conf.allowed_pairs = None


    # define_globals(conf)
    generator = DatasetGenerator(conf)
    toydata = generator.generate_dataset(conf)  # Generate toy version, apply symbolic model
    # data = generator.add_logpolar_glimpses_pandas(toydata, conf)
    data, data_pd = generator.add_logpolar_glimpses_xr(toydata, conf)
    
    # dirname = 'datasets/image_sets'
    dirname = 'datasets/image_sets_curriculum'
    if getattr(conf, "curriculum_cfg", None) is not None:
        fname_gw = build_curriculum_filename(
            curriculum=conf.curriculum,
            dataset_split=conf.dataset_split,
            test_condition=conf.test_condition,
            active_n_total_values=conf.active_n_total_values,
            noise_level=conf.noise_level,
            shapes=shapes,
            distinctiveness=distinctiveness,
            challenge=challenge,
            grid=conf.grid,
            policy=policy,
            luminances=conf.luminances,
            transform=transform,
            n_glimpses=n_glimpses,
            size=conf.size,
            trunc=trunc,
            logscale=logscale,
            revisit=revisit,
            multifield=multifield,
            coverage=coverage,
            variable_t=variable_t,
            coverage_resamples=coverage_resamples,
            dirname=dirname,
        )
    else:
        split_suffix = f'_pair-{conf.pair_group}' if getattr(conf, "pair_split", False) else ''
        num_label = f'num{conf.min_num}-{conf.max_num}'
        fname_gw = f'{dirname}/{num_label}_nl-{conf.noise_level}{trunc}{logscale}{revisit}{multifield}{coverage}{variable_t}{coverage_resamples}_{shapes}{distinctiveness}{challenge}{split_suffix}_grid{conf.grid}_policy-{policy}_lum{conf.luminances}_{transform}{n_glimpses}{conf.size}'
    if not os.path.isdir(fname_gw):
            os.makedirs(fname_gw)
            
    # Save example images for viewing
    sample = np.random.choice(np.arange(len(data.image)), 10)
    for idx in sample:
        # plt.matshow(data.iloc[idx]['noised_image'], vmin=0, vmax=1, cmap='Greys')
        plt.matshow(data['noised_image'].loc[dict(image=idx)], vmin=0, vmax=1, cmap='Greys')
        target_loc = data_pd.iloc[idx].target_coords_scaled * [generator.image_width, generator.image_height]
        # glimpse_loc = data['glimpse_coords_image'].loc[dict(image=idx)].data
        glimpse_loc = data['glimpse_coords_scaled'].loc[dict(image=idx)].data * [generator.image_width, generator.image_height]
        # target_loc = data_pd.iloc[idx].target_coords_image
        transform = data_pd.iloc[idx]['transform']
        plt.scatter(target_loc[:, 0], target_loc[:, 1], label='targets')
        plt.scatter(glimpse_loc[:, 0], glimpse_loc[:, 1], label='glimpses')
        distract_loc = data_pd.iloc[idx].distract_coords_scaled
        # if distract_loc is not None:
        if len(distract_loc) > 0:
            distract_loc = distract_loc * [generator.image_width, generator.image_height]
            plt.scatter(distract_loc[:, 0], distract_loc[:, 1], label='distractor')
        plt.legend()
        plt.axis('off')
        plt.title(f'transform={transform}')
        #plt.title(f'transform={transform}\numerosity_min={data_pd.iloc[idx]["numerosity_min"]}')
        
        plt.savefig(f'{fname_gw}/example_{transform}_{idx}.png', bbox_inches='tight', dpi=300, transparent=True, pad_inches=0)
        plt.close() 
    # We want to save both netcdf (xarray) and pickle (pandas) because some variables can't be easily saved in xarray
    # but we need xarray to be able to load/process the data within the limits of our RAM
    print(f'Saving {fname_gw}.pkl')
    data_pd.to_pickle(fname_gw + '.pkl')
               
    print(f'Saving {fname_gw}.nc')
    data.to_netcdf(fname_gw + '.nc')

    if getattr(conf, "curriculum_cfg", None) is not None:
        curriculum_log = {
            "curriculum": conf.curriculum_cfg,
            "dataset_split": conf.dataset_split,
            "test_condition": conf.test_condition,
            "train_n_total_values": conf.train_n_total_values_list,
            "test_n_total_values": conf.test_n_total_values_list,
            "inrange_n_values": conf.inrange_n_values,
            "ood_n_values": conf.ood_n_values,
            "active_n_total_values": conf.active_n_total_values,
            "task_type": conf.task_type,
            "task_restrictions": conf.task_restrictions,
            "split_stats_by_k": conf.curriculum_split_stats,
        }
        log_path = Path(fname_gw).with_suffix(".curriculum.json")
        with open(log_path, "w") as f:
            json.dump(curriculum_log, f, indent=1)
    elif conf.pair_split:
        pairs_log = {
        "pair_group": conf.pair_group,
        "pairs": conf.allowed_pairs,  
        "letter pairs": conf.allowed_pairs_letters,         
        "pair_seed": getattr(conf, "pair_seed", None),
        }
        log_path = Path(fname_gw).with_suffix(".pairs.json")
        with open(log_path, "w") as f:
            json.dump(pairs_log, f, indent=1)

if __name__ == '__main__':
    main()

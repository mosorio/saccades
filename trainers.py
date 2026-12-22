import math
import os
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib as mpl
from matplotlib import pyplot as plt
import seaborn as sns
from itertools import product
from scipy.io import savemat
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F
from torch.optim import SGD, Adam, AdamW
from torch.optim.lr_scheduler import StepLR, ReduceLROnPlateau, LambdaLR

from utils import Timer
from map_diagnostic import compute_map_metrics, compute_map_metrics_from_pred_map


criterion = nn.CrossEntropyLoss()
criterion_noreduce = nn.CrossEntropyLoss(reduction='none')
criterion_mse = nn.MSELoss()
criterion_mse_noreduce = nn.MSELoss(reduction='none')

eps=1e-10
def choose_trainer(model, loaders, config):
    if config.model_type in ['cnn', 'bigcnn', 'mlp', 'unserial', 'map2num_decoder']:
        if 'distract' in config.challenge:
            print('Using FeedForwardTrainerDistract class')
            trainer = FeedForwardTrainerDistract(model, loaders, config)
        else:
            print('Using FeedForwardTrainer class')
            trainer = FeedForwardTrainer(model, loaders, config)
    elif config.model_type == 'gated_mapper':
        trainer = TorchRNNTrainer(model, loaders, config)
    elif 'recurrent_control' in config.model_type:
        if 'distract' in config.challenge:
            trainer = RecurrentTrainerDistract(model, loaders, config)
        else:
            trainer = RecurrentTrainer(model, loaders, config)
    elif 'distract' in config.challenge:
        print('Using TrainerDistract class')
        trainer = TrainerDistract(model, loaders, config)
    else:
        print('Using Trainer class')
        trainer = Trainer(model, loaders, config)
    return trainer

def get_f1(map, locations, task_type='count'):
    map_pred = torch.round(torch.sigmoid(map))
    correct_map = map_pred.eq(locations)*1.0
    positive = map_pred.eq(1.)*1.0
    true_positive = torch.logical_and(correct_map, positive) * 1.0
    precision = true_positive.sum(dim=0) / positive.sum(dim=0)
    true = locations.sum(dim=0)
    recall = true_positive.sum(dim=0)/true
    f1 = 2*((precision * recall)/(precision + recall + eps))
    return f1.nanmean().item()

def proxy_pos_weight(map_slots, maxnum, minnum, K):
    eps = 1e-8
    # expected average number of objects

    ave_num = ((maxnum - minnum) + 1)/ 2.0
    # print("Average number of objects:", ave_num)

    # expected average positive count for each shape
    ave_num_per_shape = ave_num / 2.0
    # print("Average positive count for each shape:", ave_num_per_shape)

    # compute shape-channel weight: (neg / pos)
    neg_est = float(map_slots) - ave_num_per_shape
    # print("Estimated negative count per shape channel:", neg_est)
    pos_est = ave_num_per_shape
    # print("Estimated positive count per shape channel:", pos_est)

    base_shape_w = neg_est / (pos_est + eps)
    # print("Base shape weight:", base_shape_w)
    base_abs_w = pos_est / (neg_est + eps)
    # print("Base absent weight:", base_abs_w)

    # construct vector: [absence, shape1, shape2, ..., shapeK]
    C = K + 1
    pos_weight = torch.ones(C, dtype=torch.float32) * float(base_shape_w)
    pos_weight[0] = float(base_abs_w)

    return pos_weight


# ---------------------------------------------------------------------------
# dataset_based CE class weighting (class_weights_type='dataset_based').
# Ported from the small model's _occ_abs_frequencies/compute_abs_class_weights.
# Two adaptations vs. the small model, both purely about matching this
# pipeline's existing conventions (see loaders.py):
#   1. map targets here are one-hot (B,C,M), not class-index (B,M) -- so the
#      frequency helper takes an extra argmax step to recover class indices.
#   2. absence is class index 0 here, not the last class -- so the weight
#      vector writes w_abs to index 0 instead of index n_objects.
# ---------------------------------------------------------------------------
_ABS_WEIGHT_FNS = {
    "inv": lambda freq_abs, freq_presence: freq_presence / freq_abs,
    "sqrt_inv": lambda freq_abs, freq_presence: (freq_presence / freq_abs) ** 0.5,
}


def _resolve_abs_weight_fn(f):
    """Resolve `f` to a callable(freq_abs, freq_presence) -> w_abs.

    `f` can be a known string ("inv", "sqrt_inv") or an arbitrary callable.
    """
    if callable(f):
        return f
    if f in _ABS_WEIGHT_FNS:
        return _ABS_WEIGHT_FNS[f]
    raise ValueError(f"Unsupported abs_weight_fn={f!r}. Use one of {sorted(_ABS_WEIGHT_FNS)} or a callable.")


def _occ_abs_frequencies_onehot(map_targets_onehot, absence_class):
    """Two-way (absence vs. any-occupied) marginal frequencies over slot observations.

    map_targets_onehot : array-like of shape (..., C, M), one-hot (this pipeline's format).
    absence_class : int, the class index representing an empty slot (0 here).
    """
    class_idx = np.asarray(map_targets_onehot).argmax(axis=-2)  # (...,C,M) -> (...,M) class indices
    n_total = class_idx.size
    n_abs = int((class_idx == absence_class).sum())
    return n_abs / n_total, (n_total - n_abs) / n_total


def compute_abs_class_weights(freq_abs, freq_presence, n_classes, abs_weight_fn, absence_class=0):
    """Build an (n_classes,) CE class-weight vector from occupied/absence frequencies.

    w_abs = abs_weight_fn(freq_abs, freq_presence); all shape classes share weight=1.
    Normalized to mean 1 (no clamping). Mirrors the small model's
    compute_abs_class_weights, but writes w_abs to `absence_class` (0 here)
    instead of hardcoding the last index.
    """
    f = _resolve_abs_weight_fn(abs_weight_fn)
    weights = torch.ones(n_classes, dtype=torch.float32)
    weights[absence_class] = float(f(freq_abs, freq_presence))
    return weights / weights.mean()


def compute_presence_pos_weight(freq_abs, freq_presence, abs_weight_fn):
    """BCE pos_weight for a presence-vs-absence decision: 1 / w_abs, where w_abs is the same
    (freq_abs, freq_presence) -> weight compute_abs_class_weights uses for the joint head's
    absence class -- keeps the presence head's class-imbalance correction equivalent to the
    joint head's (both derived from the same frequencies and abs_weight_fn)."""
    f = _resolve_abs_weight_fn(abs_weight_fn)
    w_abs = float(f(freq_abs, freq_presence))
    return 1.0 / w_abs


class Trainer():
    def __init__(self, model, loaders, config):
        self.model = model
        self.train_loader, self.test_loaders = loaders
        self.config = config
        self.current_map_f1 = 0
        self.head_mode = getattr(config, 'head', 'relational')
        self.n_shapes = getattr(config, 'map_shape_count', 8) + 1
        self.map_head_type = getattr(config, 'map_head_type', 'joint')
        self.n_max= config.max_num
        self.n_min= config.min_num
        self.count_mode = getattr(config, 'count_mode', 'total')
        self.class_weights_type = getattr(config, 'class_weights_type', 'uniform')
        self.abs_weight_fn = getattr(config, 'abs_weight_fn', 'sqrt_inv')
        self.dataset_ce_weights = None
        self.presence_pos_weight = 1.0
        if self.class_weights_type == 'dataset_based':
            self.dataset_ce_weights = self._compute_dataset_based_ce_weights()
            self.presence_pos_weight = compute_presence_pos_weight(
                self.freq_abs, self.freq_presence, self.abs_weight_fn
            )
            print(f"[class_weights_type=dataset_based] presence_pos_weight={self.presence_pos_weight:.4f}")
        # self.map_neg_w = getattr(config, 'map_neg_w', 0.1)
        # self.map_focal_gamma = getattr(config, 'map_focal_gamma', 2.0)
        self.map_mode = getattr(config, 'map_mode', 'bce') 
        self.map_bce_pretrain_epochs = getattr(config, 'map_bce_pretrain_epochs', 0)
        self.use_pos_weight = getattr(config, 'pos_weight', False)
        self.bce_weight = getattr(config, 'bce_weight', 1.0)
        self.ce_weight = getattr(config, 'ce_weight', 1.0)
        self.use_loss = getattr(self.config, 'use_loss', 'both')
        self.fixed_absence_alpha = getattr(config, 'fixed_absence_alpha', 1.0)

        self.map_slots =  config.grid **2
        #self.n_shapes = getattr(config, 'max_num', 8)

        # Criteria for counting head (per-class CE)
        self.criterion_count_ce = nn.CrossEntropyLoss()
        self.criterion_count_ce_noreduce = nn.CrossEntropyLoss(reduction='none')

        # Criteria for map head (per-shape BCE)
        self.criterion_bce_map = nn.BCEWithLogitsLoss()
        self.criterion_bce_map_noreduce = nn.BCEWithLogitsLoss(reduction='none')

        self.grad_clip_norm = getattr(config, 'grad_clip_norm', 2.0)

        # Set up optimizer and scheduler
        lr_schedule = getattr(config, 'lr_schedule', 'step')
        custom_lr = getattr(config, 'lr', None)

        def make_scheduler(optimizer):
            if lr_schedule == 'flat':
                return None
            if lr_schedule == 'cosine_warmup':
                warmup_epochs = getattr(config, 'warmup_epochs', None)
                if warmup_epochs is None:
                    warmup_epochs = max(1, round(0.05 * config.n_epochs))
                total_epochs = config.n_epochs
                # Hold the full LR from the end of warmup until decay_start_frac * n_epochs, THEN
                # cosine-taper to 0 over the remaining window. A plain warmup->cosine-over-everything
                # schedule decays too early for this task: OOD-N StrictAcc keeps climbing steeply past
                # epoch 300-400 under a flat LR, so decaying across the whole back half starves the
                # model of the optimization pressure it needs exactly when it needs it most (observed:
                # a cosine_warmup run with no hold plateaued at 0.644 vs. flat LR's transient 0.835
                # peak). Holding near-full LR longer, and only tapering at the very end, aims to keep
                # that late-training capacity while still damping the flat-LR run's late collapse.
                decay_start_frac = getattr(config, 'lr_decay_start_frac', None)
                if decay_start_frac is None:
                    decay_start_frac = 0.85
                decay_start_epoch = max(warmup_epochs, round(decay_start_frac * total_epochs))
                decay_floor = getattr(config, 'lr_decay_floor', 0.0)

                def lr_lambda(epoch):
                    if epoch < warmup_epochs:
                        return (epoch + 1) / warmup_epochs
                    if epoch < decay_start_epoch:
                        return 1.0
                    progress = (epoch - decay_start_epoch) / max(1, total_epochs - decay_start_epoch)
                    cosine = 0.5 * (1 + math.cos(math.pi * min(progress, 1.0)))
                    return decay_floor + (1.0 - decay_floor) * cosine

                return LambdaLR(optimizer, lr_lambda)
            return StepLR(optimizer, step_size=config.n_epochs/20, gamma=0.7)

        if config.opt == 'SGD':
            start_lr = custom_lr if custom_lr is not None else 0.01
            mom = 0.9
            self.optimizer = SGD(model.parameters(), lr=start_lr, momentum=mom, weight_decay=config.wd)
            self.scheduler = make_scheduler(self.optimizer)
            # self.scheduler = ReduceLROnPlateau(self.optimizer, 'min', verbose=True, patience=2) # if applied on loss
            # self.scheduler = ReduceLROnPlateau(self.optimizer, 'max', verbose=True, patience=2) # if applied on acc
        elif config.opt == 'Adam':
            # start_lr = 0.01 if config.use_loss == 'num' else 0.001
            start_lr = custom_lr if custom_lr is not None else 0.001
            # amsgrad=False (PyTorch's default) to match the small model's AdamW call, which
            # passes no amsgrad kwarg.
            self.optimizer = AdamW(model.parameters(), weight_decay=config.wd, amsgrad=False, lr=start_lr)
            self.scheduler = make_scheduler(self.optimizer)
        else:
            print('Selected optimizer not implemented')
            exit()

        # Whether the glimpse sequence gets re-shuffled on every training batch (train() only --
        # test() always uses the order stored in the dataset file). Default True preserves legacy
        # behavior; the small model has no equivalent runtime reshuffle (it fixes one random order
        # per trial at generation time and uses it identically for train and eval), so this flag
        # exists to test whether that train/eval order mismatch matters, especially at OOD-N where
        # each object gets few enough glimpses that presentation order carries real information.
        self.shuffle = getattr(config, 'shuffle_glimpses', True)

        self.nclasses = self.model.output_size
        if 'unique' in config.challenge:
            max_num = 3
            min_num = 1
            self.ticks = list(range(max_num - min_num + 1))
            self.ticklabels = [str(tick + min_num) for tick in self.ticks]
            self.to_subtract = 1
        else:
            self.ticks = list(range(config.max_num - config.min_num + 1))
            self.ticklabels = [str(tick + config.min_num) for tick in self.ticks]
            self.to_subtract = config.min_num

        if config.save_act:
            # Load image metadata for testsets to be saved with activations
            self.image_metadata = [pd.read_pickle(f'{loader.filename}.pkl') for loader in self.test_loaders]
            # self.image_metadata = [xr.open_dataset(f'{loader.filename}.nc') for loader in self.test_loaders]
        if config.save_batch_confusion:
            self.batch_confusion = np.zeros((config.n_epochs, len(self.train_loader), self.nclasses, self.nclasses))

    def _compute_dataset_based_ce_weights(self):
        """One-time scan of the training set for class_weights_type='dataset_based':
        aggregate occupied/absence frequency over every batch's map target, once,
        matching the small model's "computed once... from the aggregate frequency"
        semantics (not recomputed per batch/epoch, unlike 'example_based').
        """
        n_abs = 0
        n_total = 0
        for batch in self.train_loader:
            locations = batch[4]  # (ind, input, target, num_dist, locations, shape_label, pass_count, *extra)
            class_idx = locations.argmax(dim=1)  # (B, C, M) -> (B, M)
            n_total += class_idx.numel()
            n_abs += int((class_idx == 0).sum().item())
        freq_abs = n_abs / n_total
        freq_presence = 1.0 - freq_abs
        self.freq_abs = freq_abs
        self.freq_presence = freq_presence
        weights = compute_abs_class_weights(
            freq_abs, freq_presence, self.n_shapes, self.abs_weight_fn, absence_class=0
        )
        print(f"[class_weights_type=dataset_based] freq_abs={freq_abs:.4f} freq_presence={freq_presence:.4f} weights={weights.tolist()}")
        return weights

    # def _countvec_losses_and_metrics(self, pred_num, count_targets):
    #     """
    #     Counting head helper.
    #     pred_num:      (B, C, K+1) logits
    #     count_targets: (B, C) ints in 0..K

    #     Returns:
    #     num_loss_scalar : scalar CE over all (b,c) [for backprop]
    #     per_sample_ce   : (B,)   mean CE per sample (avg over classes)
    #     per_class_loss  : (C,)   mean CE per class (avg over batch)
    #     per_class_acc   : (C,)   mean accuracy per class
    #     acc             : float  accuracy
    #     pred_counts     : (B, C) argmax predictions in 0..K
    #     """
    #     # print(pred_num.shape)
    #     # print(count_targets.shape)
    #     #print("shape:", pred_num.shape)
    #     B, C, K1 = pred_num.shape
    #     logits_flat  = pred_num.view(B * C, K1)       # (B*C, K+1)
    #     targets_flat = count_targets.view(-1)         # (B*C,)

    #     # Unreduced CE per (b,c)
    #     print("logits_flat_shape", logits_flat.shape)
    #     print("targets_flat_shape", targets_flat.shape)
    #     print("logits_flat", targets_flat[:10])
    #     print("targets_flat", logits_flat[:10])
    #     ce_nc = self.criterion_count_ce_noreduce(logits_flat, targets_flat)  # (B*C,)

    #     # Derive everything from ce_nc
    #     per_sample_ce  = ce_nc.view(B, C).mean(dim=1)  # (B,)
    #     per_class_loss = ce_nc.view(B, C).mean(dim=0)  # (C,)
    #     num_loss_scalar = ce_nc.mean()                 # scalar

    #     # Predictions & accuracies
    #     with torch.no_grad():
    #         pred_counts   = pred_num.argmax(dim=-1)           # (B, C)
    #         correct_mat   = (pred_counts == count_targets)    # (B, C)

    #         per_class_acc = correct_mat.float().mean(dim=0)   # (C,)
    #         # acc_macro     = per_class_acc.mean().item()
    #         # acc_micro     = correct_mat.float().mean().item()
    #         strict_correct = correct_mat.all(dim=1)            # (B,)
    #         acc      = strict_correct.float().mean().item()

    #     return (num_loss_scalar, per_sample_ce, per_class_loss, per_class_acc,
    #             acc, pred_counts)

    def _countvec_losses_and_metrics(self, pred_num, count_targets):
        # print('pred_num shape:', pred_num.shape)
        # print('count_targets shape:', count_targets.shape)
        B, C, K1 = pred_num.shape  # K1 = K+1 counts
        losses = []
        per_class_loss = []

        for c in range(C):
            logits_c = pred_num[:, c, :]          # [B, K+1]
            targets_c = count_targets[:, c]       # [B]
            ce_c = self.criterion_count_ce_noreduce(logits_c, targets_c)  # [B]
            losses.append(ce_c)
            per_class_loss.append(ce_c.mean())

        ce_nc = torch.stack(losses)               # [C, B]
        ce_nc = ce_nc.transpose(0, 1).reshape(-1) # (B*C,)
        num_loss_scalar = ce_nc.mean()

        per_sample_ce  = ce_nc.view(B, C).mean(dim=1)  # (B,)
        per_class_loss = ce_nc.view(B, C).mean(dim=0)  # (C,)

        with torch.no_grad():
            pred_counts   = pred_num.argmax(dim=-1)      # (B, C)
            correct_mat   = pred_counts.eq(count_targets)
            per_class_acc = correct_mat.float().mean(dim=0)  # (C,)
            strict_correct = correct_mat.all(dim=1)           # (B,)
            acc = strict_correct.float().mean().item()

        return (num_loss_scalar, per_sample_ce, per_class_loss,
                per_class_acc, acc, pred_counts)
    
    def _totalcount_ce_loss_and_acc(self, num_logits, total_targets):

        # print("pred_num.shape:", tuple(num_logits.shape))   # should be (B, K+1)
        # print("target.shape:", tuple(total_targets.shape))            # should be (B,)
        # print("target unique:", torch.unique(total_targets).tolist())# should be within [0..K]

        loss = self.criterion_count_ce(num_logits, total_targets)
        with torch.no_grad():
            preds = num_logits.argmax(dim=1)
            acc = (preds == total_targets).float().mean().item() * 100.0
        return loss, acc, preds

    # def _per_shape_map_bce_and_f1(self, map_logits, map_targets):
    #     neg_w = self.map_neg_w
    #     focal_gamma = self.map_focal_gamma

    #     B, S, M = map_logits.shape # B=batch, S=shapes, M=map cells

    #     # elementwise BCE (no reduction) and reshape to [B,S,M]
    #     per_elem = self.criterion_bce_count_noreduce(                  
    #         map_logits.view(B * S, M),
    #         map_targets.view(B * S, M).float()
    #     ).view(B, S, M)  

    #     present = (map_targets.sum(dim=2) > 0).float()                 # [B,S]  (1 if present, 0 if absent)
    #     w_shape = torch.where(present > 0, 1.0, neg_w)                 # [B,S] assigns weight 1.0 to present shapes and a small neg_w to absent shapes.
    #     w = w_shape.unsqueeze(-1)                                      # [B,S,1] broadcast across cells

    #     if focal_gamma and focal_gamma > 0.0:
    #         #present_mask = (present > 0).unsqueeze(-1).float()   # [B,S,1]
    #         p = torch.sigmoid(map_logits)                              # [B,S,M] predicted probabilities   
    #         y = map_targets.float()
    #         pt = torch.where(y > 0.5, p, 1.0 - p)                      # [B,S,M] the model’s probability of the true label per cell
    #         focal_w = (1.0 - pt).clamp_min(0).pow(focal_gamma)         # [B,S,M] down-weights easy cells (pt≈1) and up-weights hard cells (pt≈0) (1 - pt)^gamma
    #         per_elem = per_elem * focal_w                              # apply focal modulation
    #         #per_elem = per_elem * torch.where(present_mask > 0, focal_w, 1.0)

    #     denom = (w.sum() * M).clamp_min(1e-8)                          # total effective weight across all cells
    #     loss = (per_elem * w).sum() / denom                            # scalar

    #     per_shape_weight = (w_shape.sum(dim=0) * M).clamp_min(1e-8)    # [S]
    #     per_shape_loss = (per_elem * w).sum(dim=(0, 2)) / per_shape_weight

    #     present_mask = (present > 0).unsqueeze(-1).float()             # [B,S,1]
    #     absent_mask  = 1.0 - present_mask                              # [B,S,1]

    #     # Unweighted subset averages (useful to see each subset’s raw difficulty)
    #     denom_present = (present.sum() * M).clamp_min(1e-8)            # scalar
    #     denom_absent  = (((B*S) - present.sum()) * M).clamp_min(1e-8)

    #     present_loss = (per_elem * present_mask).sum() / denom_present 
    #     absent_loss  = (per_elem * absent_mask ).sum() / denom_absent  

    #     with torch.no_grad():
    #         preds = (torch.sigmoid(map_logits) > 0.5).long()
    #         tp = (preds * map_targets).sum(dim=(0, 2)).float()
    #         fp = (preds * (1 - map_targets)).sum(dim=(0, 2)).float()
    #         fn = ((1 - preds) * map_targets).sum(dim=(0, 2)).float()
    #         tn = ((1 - preds) * (1 - map_targets)).sum(dim=(0, 2)).float()
    #         precision = tp / (tp + fp + 1e-8)           # how many predicted 1s were correct
    #         recall    = tp / (tp + fn + 1e-8)           # how many 1s were hit
    #         specificity = tn / (tn + fp + 1e-8)         # how many 0s were hit
    #         f1_per_s  = 2 * precision * recall / (precision + recall + 1e-8)
    #         map_f1 = f1_per_s.mean().item() * 100.0
    #         per_shape_acc = (preds == map_targets).float().mean(dim=(0, 2)).cpu().numpy()
    #         strict_correct = (preds == map_targets).all(dim=2).float().mean(dim=0).cpu().numpy()
            

    #     return loss, map_f1, per_shape_loss, per_shape_acc, strict_correct, recall.cpu().numpy(), specificity.cpu().numpy(), precision.cpu().numpy(), present_loss.item(), absent_loss.item()


    def _map_loss_bce_ce_and_f1(self, map_logits, map_targets, alpha=1.0):
        """
        map_logits : [B, C, M]  (C = n_shapes + 1, including 'absent')
        map_targets: [B, C, M]  0/1 one-hot over (shapes + absent) per slot
        lambda_*   : weights when mode == "both"
        """
        B, C, M = map_logits.shape
        C_targets = map_targets.shape[1]   # expected C_targets = n_shapes + 1 (including absence)
        C_logits = map_logits.shape[1]
        device = map_logits.device

        # ------------------------------------------
        # Prepare BCE (elementwise) with pos weights
        # ------------------------------------------

        pos_w = proxy_pos_weight(
            map_slots=self.map_slots,
            maxnum=self.n_max,
            minnum=self.n_min,
            K=self.n_shapes - 1
        )
        pos_weight = pos_w.view(1, C, 1).expand(B, C, M).reshape(B * C, M)
        pos_weight = pos_weight.to(device)

        self.criterion_bce_map_noreduce_pos_weights = nn.BCEWithLogitsLoss(pos_weight=pos_weight, reduction='none')

        # ---------- BCE ----------
        # elementwise BCE, shape [B, C, M]
        if self.use_pos_weight:
            per_elem = self.criterion_bce_map_noreduce_pos_weights(
                map_logits.view(B * C, M),
                map_targets.view(B * C, M).float()
            ).view(B, C, M)  
        else:   
            per_elem = self.criterion_bce_map_noreduce(map_logits.view(B * C, M), 
                                                   map_targets.view(B * C, M).float()).view(B, C, M)  

        # simple mean BCE
        bce_loss = per_elem.mean()

        # per-shape BCE loss: average over batch and slots
        per_shape_loss = per_elem.mean(dim=(0, 2))  # [C]

        present = (map_targets.sum(dim=2) > 0).float()  # [B,C]
        present_mask = (present > 0).unsqueeze(-1).float()  # [B,C,1]
        absent_mask  = 1.0 - present_mask

        denom_present = (present.sum() * M).clamp_min(1e-8)
        denom_absent  = (((B * C) - present.sum()) * M).clamp_min(1e-8)

        present_loss = (per_elem * present_mask).sum() / denom_present
        absent_loss  = (per_elem * absent_mask ).sum() / denom_absent

        # ---------- CE ----------
        if self.map_mode in ("ce", "both"):
            ce_targets = map_targets.argmax(dim=1)  # [B,M], values in 0..C-1

            # logits: [B,M,C] -> [B*M, C]
            logits_flat  = map_logits.permute(0, 2, 1).reshape(B * M, C)
            targets_flat = ce_targets.reshape(B * M)

            if self.dataset_ce_weights is not None:
                ce_loss_per_element = F.cross_entropy(
                    logits_flat, targets_flat,
                    weight=self.dataset_ce_weights.to(device),
                    reduction='none',
                )
            else:
                ce_loss_per_element = self.criterion_count_ce_noreduce(logits_flat, targets_flat)
            ce_loss = ce_loss_per_element.mean()

        elif self.map_mode == "fixed_absence":
            # Build logits_full by replacing absence logit with constant alpha
            if C_logits == C_targets:
                shape_logits = map_logits[:, 1:, :].contiguous()  # [B, C, M]
            elif C_logits == (C_targets - 1):
                shape_logits = map_logits
            else:
                raise ValueError(f"Unexpected map_logits channels {C_logits} for fixed_absence path")
            
            # Build absent constant (detached -> won't get gradients)
            absent_logits = torch.full((B, 1, M), float(alpha), device=device, dtype=shape_logits.dtype).detach()
            logits_full_for_ce = torch.cat([absent_logits, shape_logits], dim=1)  # [B, C_targets, M]
            # print("logits_full_for_ce shape:", logits_full_for_ce.shape)
            # print("logits_full_for_ce:", logits_full_for_ce[:2, :, :])

            # Permute to [B, M, C] because we do slot-wise softmax
            logits_per_slot = logits_full_for_ce.permute(0, 2, 1)  # [B, M, C]
            B_, M_, C_ = logits_per_slot.shape

            softmax = torch.nn.Softmax(dim=-1)
            probs_slot = softmax(logits_per_slot)                  # [B, M, C]
            logp_slot = torch.log(probs_slot.clamp(min=eps))       # [B, M, C]

            # Flatten for NLLLoss and compute per-slot losses with reduction='none'
            logp_flat = logp_slot.reshape(-1, C_)             # [B*M, C]
            # print("logp_flat:", logp_flat[:20, :])
            # print("logp_flat shape:", logp_flat.shape)
            targets_flat = map_targets.argmax(dim=1).reshape(-1)  # [B*M], values in 0..C-1
            # print("targets_flat:", targets_flat[:20])
            # print("targets_flat shape:", targets_flat.shape)

            # NLLLoss: using mean reduction over all slots (B*M)
            nll = torch.nn.NLLLoss(reduction='mean')
            ce_loss = nll(logp_flat, targets_flat)                 # scalar


        # ---------- combine losses ----------
        if self.map_mode == "bce":
            total_loss = bce_loss
        elif self.map_mode == "ce":
            total_loss = ce_loss
        elif self.map_mode == "both":
            total_loss = self.bce_weight * bce_loss + self.ce_weight * ce_loss
        else:
            total_loss = ce_loss

        # ---------- metrics from BCE ----------
        with torch.no_grad():
            probs = torch.sigmoid(map_logits)            # [B,C,M]
            preds = (probs > 0.5).long()                 # binarised predictions

            tp = (preds * map_targets).sum(dim=(0, 2)).float()
            fp = (preds * (1 - map_targets)).sum(dim=(0, 2)).float()
            fn = ((1 - preds) * map_targets).sum(dim=(0, 2)).float()
            tn = ((1 - preds) * (1 - map_targets)).sum(dim=(0, 2)).float()

            precision   = tp / (tp + fp + 1e-8)
            recall      = tp / (tp + fn + 1e-8)
            specificity = tn / (tn + fp + 1e-8)
            f1_per_c    = 2 * precision * recall / (precision + recall + 1e-8)

            map_f1 = f1_per_c.mean().item() * 100.0

            per_shape_acc = (preds == map_targets).float().mean(dim=(0, 2)).cpu().numpy()
            strict_correct = (preds == map_targets).all(dim=2).float().mean(dim=0).cpu().numpy()

        return (
            total_loss,
            map_f1,
            per_shape_loss,
            per_shape_acc,
            strict_correct,
            recall.cpu().numpy(),
            specificity.cpu().numpy(),
            precision.cpu().numpy(),
            present_loss.item(),
            absent_loss.item(),
        )

    def _presence_map_loss_and_f1(self, map_logits, map_targets):
        """
        map_logits : [B, C, M] -- channel 0 is PresenceMapHead's raw presence logit (high = present),
                     channels 1..C-1 are per-shape value logits. Note this is the OPPOSITE polarity of
                     MapHead's channel 0 (one option -- absence -- in a joint softmax, high = absent).
        map_targets: [B, C, M] -- same one-hot-over-(absence + shapes) convention loaders.py already
                     produces for _map_loss_bce_ce_and_f1 (channel 0 = 1 if the slot is absent).

        Loss is a direct port of the reference's presence_map_loss (dorsal/train.py): per slot,
        BCE(presence) + CE(value, masked to present slots) -- summed, NOT separately weighted or
        separately normalized -- then scaled by a single per-slot weight looked up by the slot's
        TRUE class (self.dataset_ce_weights, the same class-weight vector the joint head already
        uses under class_weights_type=dataset_based), then averaged over every slot (present or
        not). This replaced an earlier, independently-designed loss (separate bce_weight/ce_weight,
        a presence-only pos_weight, and CE normalized over present slots only) that double-corrected
        for class imbalance relative to the reference's single by-true-class weight.

        Predictions for metrics: presence is thresholded at p>0.5 (presence_logit>0), but the shape
        channels are decided by argmax over value_logits, NOT independently sigmoid-thresholded --
        value_logits are CE-trained (a mutually-exclusive decision over classes, only meaningful
        relative to each other), so an independent per-channel sigmoid>0.5 rule (valid for the joint
        head's BCE-trained channels) can easily leave zero or several channels "on" at once even when
        the argmax prediction is correct, silently making StrictAcc near-impossible regardless of how
        good the underlying classification is. This mirrors the reference branch's own
        decision_scores (dorsal/model.py): absent if p<0.5, else the single best value.
        """
        B, C, M = map_logits.shape

        presence_logit = map_logits[:, 0, :]                        # [B, M], high = present
        value_logits = map_logits[:, 1:, :]                         # [B, C-1, M]
        true_class = map_targets.argmax(dim=1)                      # [B, M], 0 = absent, 1..C-1 = shape
        presence_target = (true_class != 0).float()                 # [B, M], 1 = present

        presence_bce = F.binary_cross_entropy_with_logits(presence_logit, presence_target, reduction='none')
        value_ce = F.cross_entropy(
            value_logits.permute(0, 2, 1).reshape(B * M, C - 1),
            (true_class - 1).clamp(min=0).reshape(B * M),
            reduction='none',
        ).view(B, M) * presence_target

        per_slot_loss = presence_bce + value_ce
        if self.dataset_ce_weights is not None:
            per_slot_loss = per_slot_loss * self.dataset_ce_weights.to(map_logits.device)[true_class]
        total_loss = per_slot_loss.mean()

        # Reassemble a MapHead-equivalent logits tensor (channel 0 = absence polarity) so per_elem's
        # diagnostic (not the training loss) BCE breakdown below stays comparable across head types.
        joint_equivalent_logits = torch.cat((-presence_logit.unsqueeze(1), value_logits), dim=1)

        with torch.no_grad():
            probs = torch.sigmoid(joint_equivalent_logits)
            # Predictions: presence by threshold (p>0.5), shape by argmax over value_logits -- NOT an
            # independent sigmoid>0.5 per shape channel (see docstring: value_logits are CE-trained,
            # a mutually-exclusive decision, so thresholding each channel alone is miscalibrated).
            presence_pred = (presence_logit > 0).long()                        # [B, M], 1 = present
            value_pred_idx = value_logits.argmax(dim=1)                       # [B, M]
            value_pred_onehot = F.one_hot(value_pred_idx, num_classes=C - 1).permute(0, 2, 1).long()  # [B, C-1, M]
            preds = torch.cat(
                ((1 - presence_pred).unsqueeze(1), value_pred_onehot * presence_pred.unsqueeze(1)),
                dim=1,
            )                                                                 # [B, C, M], one-hot

            tp = (preds * map_targets).sum(dim=(0, 2)).float()
            fp = (preds * (1 - map_targets)).sum(dim=(0, 2)).float()
            fn = ((1 - preds) * map_targets).sum(dim=(0, 2)).float()
            tn = ((1 - preds) * (1 - map_targets)).sum(dim=(0, 2)).float()

            precision   = tp / (tp + fp + 1e-8)
            recall      = tp / (tp + fn + 1e-8)
            specificity = tn / (tn + fp + 1e-8)
            f1_per_c    = 2 * precision * recall / (precision + recall + 1e-8)
            map_f1 = f1_per_c.mean().item() * 100.0

            per_shape_acc = (preds == map_targets).float().mean(dim=(0, 2)).cpu().numpy()
            strict_correct = (preds == map_targets).all(dim=2).float().mean(dim=0).cpu().numpy()

            present = (map_targets.sum(dim=2) > 0).float()
            present_mask = (present > 0).unsqueeze(-1).float()
            absent_mask = 1.0 - present_mask
            per_elem = F.binary_cross_entropy_with_logits(joint_equivalent_logits, map_targets.float(), reduction='none')
            per_shape_loss = per_elem.mean(dim=(0, 2))
            denom_present = (present.sum() * M).clamp_min(1e-8)
            denom_absent = (((B * C) - present.sum()) * M).clamp_min(1e-8)
            present_loss = (per_elem * present_mask).sum() / denom_present
            absent_loss = (per_elem * absent_mask).sum() / denom_absent

        return (
            total_loss,
            map_f1,
            per_shape_loss,
            per_shape_acc,
            strict_correct,
            recall.cpu().numpy(),
            specificity.cpu().numpy(),
            precision.cpu().numpy(),
            present_loss.item(),
            absent_loss.item(),
        )


    def _map_logits_for_metrics(self, map_logits):
        logits = map_logits.detach().clone()
        if self.map_mode == "fixed_absence":
            logits[:, 0, :] = self.fixed_absence_alpha
        if self.map_head_type == "presence":
            # Channel 0 is a presence logit (high = present) here, the opposite polarity of the
            # absence-polarity channel 0 every other map_mode/compute_map_metrics call expects
            # (high = absent). Negate so downstream metric code stays unchanged.
            logits[:, 0, :] = -logits[:, 0, :]
        return logits

    def _presence_pred_shape_map(self, map_logits):
        """One-hot (B,C,M) prediction for a presence head, decided the same two-stage way
        as _presence_map_loss_and_f1's own preds: presence by threshold (logit>0), value by
        argmax over value_logits only when present. Needed because presence_logit (BCE-trained)
        and value_logits (CE-trained, relative to each other only) are never on a comparable
        scale, so a single argmax across all channels together is not a valid way to decide this head's predictions."""
        with torch.no_grad():
            presence_logit = map_logits[:, 0, :]
            value_logits = map_logits[:, 1:, :]
            C = map_logits.shape[1]

            presence_pred = (presence_logit > 0).long()
            value_pred_idx = value_logits.argmax(dim=1)
            value_pred_onehot = F.one_hot(value_pred_idx, num_classes=C - 1).permute(0, 2, 1).long()
            pred_shape_map = torch.cat(
                ((1 - presence_pred).unsqueeze(1), value_pred_onehot * presence_pred.unsqueeze(1)),
                dim=1,
            )
        return pred_shape_map.cpu().numpy()

    def train_network(self):
        config = self.config
        device = config.device
        n_epochs = config.n_epochs
        base_name = getattr(config, "base_name", "run")

        avg_num_objects = config.max_num - ((config.max_num-config.min_num)/2)
        n_locs = config.grid**2
        weight_full = (n_locs - avg_num_objects)/ (avg_num_objects+2) # 9 for 9 locations
        weight_count = (n_locs - avg_num_objects)/ avg_num_objects
        pos_weight_count = torch.ones([n_locs], device=device) * weight_count
        pos_weight_full = torch.ones([n_locs], device=device) * weight_full
        self.criterion_bce_full = nn.BCEWithLogitsLoss(pos_weight=pos_weight_full)
        self.criterion_bce_count = nn.BCEWithLogitsLoss(pos_weight=pos_weight_count)
        self.criterion_bce_full_noreduce = nn.BCEWithLogitsLoss(pos_weight=pos_weight_full, reduction='none')
        self.criterion_bce_count_noreduce = nn.BCEWithLogitsLoss(pos_weight=pos_weight_count, reduction='none')


        counting = (getattr(config, 'head', 'relational') == 'counting')
        map_only = (getattr(config, 'head', 'relational') == 'map')
        print("mead mode:", counting, "map_only:", map_only)

        # ------------------------------
        # Allocate training arrays
        # ------------------------------
        train_loss = np.zeros((n_epochs + 1,))
        train_acc_map = np.zeros((n_epochs + 1,))  # map F1 or -1 if unused

        train_count_num_loss = np.zeros((n_epochs + 1,))
        train_dist_num_loss  = np.zeros((n_epochs + 1,))  # unused here
        train_all_num_loss   = np.zeros((n_epochs + 1,))  # unused here

        train_count_map_loss = np.zeros((n_epochs + 1,))  # unused here
        train_dist_map_loss  = np.zeros((n_epochs + 1,))  # unused here
        train_full_map_loss  = np.zeros((n_epochs + 1,))  # unused here

        train_sh_loss = np.zeros((n_epochs + 1,))

        
        train_percls_loss        = np.zeros((n_epochs + 1, self.n_shapes))
        train_percls_acc         = np.zeros((n_epochs + 1, self.n_shapes))
        # train_percls_strict_acc  = np.zeros((n_epochs + 1, self.n_shapes))
        # train_percls_precision   = np.zeros((n_epochs + 1, self.n_shapes))
        # train_percls_recall      = np.zeros((n_epochs + 1, self.n_shapes))
        # train_percls_specificity = np.zeros((n_epochs + 1, self.n_shapes))
        train_present_loss      = np.zeros((n_epochs + 1,))
        train_absent_loss       = np.zeros((n_epochs + 1,))

        train_overall_acc       = np.zeros((n_epochs + 1,))
        train_presence_acc      = np.zeros((n_epochs + 1,))
        train_absence_acc       = np.zeros((n_epochs + 1,))
        train_shape_jaccard    = np.zeros((n_epochs + 1,))
        train_strict_acc            = np.zeros((n_epochs + 1,))
        train_mean_per_shape_acc    = np.zeros((n_epochs + 1,))
        train_mean_per_location_acc = np.zeros((n_epochs + 1,))

        train_acc_count = np.zeros((n_epochs + 1,))  
        train_acc_dist  = np.zeros((n_epochs + 1,))  # unused here
        train_acc_all   = np.zeros((n_epochs + 1,))  # unused here

        # ------------------------------
        # Allocate test arrays 
        # ------------------------------
        n_test_sets = len(self.test_loaders)

        test_loss = [np.zeros((n_epochs + 1,)) for _ in range(n_test_sets)]

        test_count_map_loss = [np.zeros((n_epochs + 1,)) for _ in range(n_test_sets)]
        test_dist_map_loss  = [np.zeros((n_epochs + 1,)) for _ in range(n_test_sets)]
        test_full_map_loss  = [np.zeros((n_epochs + 1,)) for _ in range(n_test_sets)]

        test_count_num_loss = [np.zeros((n_epochs + 1,)) for _ in range(n_test_sets)]
        test_dist_num_loss  = [np.zeros((n_epochs + 1,)) for _ in range(n_test_sets)]
        test_all_num_loss   = [np.zeros((n_epochs + 1,)) for _ in range(n_test_sets)]

        test_sh_loss  = [np.zeros((n_epochs + 1,)) for _ in range(n_test_sets)]
        test_acc_count = [np.zeros((n_epochs + 1,)) for _ in range(n_test_sets)]
        test_acc_map   = [np.zeros((n_epochs + 1,)) for _ in range(n_test_sets)]

        test_percls_loss        = [np.zeros((n_epochs + 1, self.n_shapes)) for _ in range(n_test_sets)]
        test_percls_acc         = [np.zeros((n_epochs + 1, self.n_shapes)) for _ in range(n_test_sets)]
        # test_percls_strict_acc  = [np.zeros((n_epochs + 1, self.n_shapes)) for _ in range(n_test_sets)]
        # test_percls_precision   = [np.zeros((n_epochs + 1, self.n_shapes)) for _ in range(n_test_sets)]
        # test_percls_recall      = [np.zeros((n_epochs + 1, self.n_shapes)) for _ in range(n_test_sets)]
        # test_percls_specificity = [np.zeros((n_epochs + 1, self.n_shapes)) for _ in range(n_test_sets)]
        test_present_loss      = [np.zeros((n_epochs + 1,)) for _ in range(n_test_sets)]
        test_absent_loss       = [np.zeros((n_epochs + 1,)) for _ in range(n_test_sets)]

        test_overall_acc       = [np.zeros((n_epochs + 1,)) for _ in range(n_test_sets)]
        test_presence_acc      = [np.zeros((n_epochs + 1,)) for _ in range(n_test_sets)]
        test_absence_acc       = [np.zeros((n_epochs + 1,)) for _ in range(n_test_sets)]
        test_shape_jaccard    = [np.zeros((n_epochs + 1,)) for _ in range(n_test_sets)]
        test_strict_acc            = [np.zeros((n_epochs + 1,)) for _ in range(n_test_sets)]
        test_mean_per_shape_acc    = [np.zeros((n_epochs + 1,)) for _ in range(n_test_sets)]
        test_mean_per_location_acc = [np.zeros((n_epochs + 1,)) for _ in range(n_test_sets)]

        test_acc_dist  = [np.zeros((n_epochs + 1,)) for _ in range(n_test_sets)]
        test_acc_all   = [np.zeros((n_epochs + 1,)) for _ in range(n_test_sets)]

        test_results = pd.DataFrame()
        confs = [[None for _ in self.test_loaders] for _ in range(n_epochs + 1)]

        # ===========================
        # ===== BEFORE TRAINING =====
        # ===========================
        if counting or map_only:
            print("COUNTING HEAD" if counting else "MAP-ONLY HEAD")
            ep_tr_loss, tr_num_loss, tr_acc, _, tr_map_loss, tr_df, _, tr_map_f1, tr_percls_acc, tr_percls_loss, tr_percls_map_strict, \
            tr_percls_map_prec, tr_percls_map_recall, tr_percls_map_spec, tr_present_loss, tr_absent_loss, tr_overall_acc, tr_presence_acc, tr_absence_acc, tr_shape_jaccard, \
            tr_strict_acc, tr_mean_per_shape_acc, tr_mean_per_location_acc = \
                self.test(self.train_loader, 0)

            train_loss[0]           = ep_tr_loss
            train_count_num_loss[0] = tr_num_loss
            train_acc_count[0]      = tr_acc  
            train_count_map_loss[0] = tr_map_loss                            
            train_acc_map[0]        = tr_map_f1 

            train_percls_acc[0]     = tr_percls_acc
            train_percls_loss[0]    = tr_percls_loss 
            # train_percls_strict_acc[0]  = tr_percls_map_strict
            # train_percls_precision[0]   = tr_percls_map_prec
            # train_percls_recall[0]      = tr_percls_map_recall
            # train_percls_specificity[0] = tr_percls_map_spec
            train_present_loss[0]       = tr_present_loss
            train_absent_loss[0]        = tr_absent_loss

            train_overall_acc[0]       = tr_overall_acc
            train_presence_acc[0]      = tr_presence_acc
            train_absence_acc[0]       = tr_absence_acc
            train_shape_jaccard[0]    = tr_shape_jaccard
            train_strict_acc[0]            = tr_strict_acc
            train_mean_per_shape_acc[0]    = tr_mean_per_shape_acc
            train_mean_per_location_acc[0] = tr_mean_per_location_acc

            # train_acc_map[0]        = -1
            # train_sh_loss[0]        = -1
            # train_count_map_loss[0] = -1
            # train_full_map_loss[0]  = -1
            # train_dist_map_loss[0]  = -1

            for ts, test_loader in enumerate(self.test_loaders):
                te_loss, te_num_loss, te_acc, _, te_map_loss, epoch_df, conf, te_map_f1, te_percls_acc, te_percls_loss, te_percls_map_strict, te_percls_map_prec, te_percls_map_recall, te_percls_map_spec, \
                te_present_loss, te_absent_loss, te_overall_acc, te_presence_acc, te_absence_acc, te_shape_jaccard, \
                te_strict_acc, te_mean_per_shape_acc, te_mean_per_location_acc = \
                    self.test(test_loader, 0)
                
                epoch_df['train shapes'] = str(getattr(config, 'train_shapes', ''))
                epoch_df['test shapes']  = str(getattr(test_loader, 'shapes', ''))
                epoch_df['test lums']    = str(getattr(test_loader, 'lums', ''))
                epoch_df['testset']      = getattr(test_loader, 'testset', '')
                epoch_df['viewing']      = getattr(test_loader, 'viewing', '')
                epoch_df['repetition']   = getattr(config, 'rep', None)
                test_results = pd.concat((test_results, epoch_df), ignore_index=True)



                test_loss[ts][0]           = te_loss
                test_count_num_loss[ts][0] = te_num_loss
                test_acc_count[ts][0]      = te_acc

                test_count_map_loss[ts][0] = te_map_loss                        
                test_acc_map[ts][0]        = te_map_f1                         

                test_full_map_loss[ts][0]  = -1
                test_dist_map_loss[ts][0]  = -1

                test_percls_acc[ts][0]     = te_percls_acc
                test_percls_loss[ts][0]    = te_percls_loss
                # test_percls_strict_acc[ts][0]  = te_percls_map_strict
                # test_percls_precision[ts][0]   = te_percls_map_prec
                # test_percls_recall[ts][0]      = te_percls_map_recall
                # test_percls_specificity[ts][0] = te_percls_map_spec
                test_present_loss[ts][0]       = te_present_loss
                test_absent_loss[ts][0]        = te_absent_loss

                test_overall_acc[ts][0]       = te_overall_acc
                test_presence_acc[ts][0]      = te_presence_acc
                test_absence_acc[ts][0]       = te_absence_acc
                test_shape_jaccard[ts][0]    = te_shape_jaccard
                test_strict_acc[ts][0]            = te_strict_acc
                test_mean_per_shape_acc[ts][0]    = te_mean_per_shape_acc
                test_mean_per_location_acc[ts][0] = te_mean_per_location_acc

                confs[0][ts] = conf

                # test_acc_map[ts][0]        = -1
                # test_sh_loss[ts][0]        = -1
                # test_count_map_loss[ts][0] = -1
                # test_full_map_loss[ts][0]  = -1
                # test_dist_map_loss[ts][0]  = -1
                # confs[0][ts] = conf

            # print(f'Before Training [COUNTING]: Train Loss={train_count_num_loss[0]:.4f}  Accuracy={train_acc_count[0]:.2f}%')
            # print(f'Test OOD (Pairs/Lum/Both) Loss='
            #     f'{test_count_num_loss[1][0]:.4f}/{test_count_num_loss[2][0]:.4f}/{test_count_num_loss[3][0]:.4f} '
            #     f' Accuracy='
            #     f'{test_acc_count[1][0]:.2f}%/{test_acc_count[2][0]:.2f}%/{test_acc_count[3][0]:.2f}%')
            
            print(f'Before Training [COUNTING]: Train NumLoss={train_count_num_loss[0]:.4f}  '
                f'Count Acc={train_acc_count[0]:.2f}%  MapLoss={train_count_map_loss[0]:.4f}  MapF1={train_acc_map[0]:.2f}%')  
            if n_test_sets >= 1:  
                print(f'Val: NumLoss={test_count_num_loss[0][0]:.4f}  Acc={test_acc_count[0][0]:.2f}%  '
                    f'MapLoss={test_count_map_loss[0][0]:.4f}  MapF1={test_acc_map[0][0]:.2f}%')  
            if n_test_sets >= 4:  
                print(f'Test OOD (Pairs/Lum/Both) NumLoss='
                    f'{test_count_num_loss[1][0]:.4f}/{test_count_num_loss[2][0]:.4f}/{test_count_num_loss[3][0]:.4f}  '
                    f'Acc='
                    f'{test_acc_count[1][0]:.2f}%/{test_acc_count[2][0]:.2f}%/{test_acc_count[3][0]:.2f}%  '
                    f'MapLoss='
                    f'{test_count_map_loss[1][0]:.4f}/{test_count_map_loss[2][0]:.4f}/{test_count_map_loss[3][0]:.4f}  ' 
                    f'MapF1='
                    f'{test_acc_map[1][0]:.2f}%/{test_acc_map[2][0]:.2f}%/{test_acc_map[3][0]:.2f}%')  


        else:
            # Original relational path: evaluate TRAIN and all TEST sets
            print("RELATIONAL HEAD")
            
            ep_tr_loss, ep_tr_num_loss, tr_accuracy, ep_tr_sh_loss, ep_tr_map_loss, _, _, tr_map_acc = self.test(self.train_loader, 0)

            train_loss[0]           = ep_tr_loss
            train_count_num_loss[0] = ep_tr_num_loss
            train_acc_count[0]      = tr_accuracy
            train_sh_loss[0]        = ep_tr_sh_loss
            # unpack map tuple to count/full
            train_count_map_loss[0], train_full_map_loss[0] = ep_tr_map_loss
            train_acc_map[0] = tr_map_acc

            for ts, test_loader in enumerate(self.test_loaders):
                epoch_te_loss, epoch_te_num_loss, te_accuracy, epoch_te_sh_loss, epoch_te_map_loss, epoch_df, conf, te_map_acc = \
                    self.test(test_loader, 0)
                
                epoch_df['train shapes'] = str(getattr(config, 'train_shapes', ''))
                epoch_df['test shapes']  = str(getattr(test_loader, 'shapes', ''))
                epoch_df['test lums']    = str(getattr(test_loader, 'lums', ''))
                epoch_df['testset']      = getattr(test_loader, 'testset', '')
                epoch_df['viewing']      = getattr(test_loader, 'viewing', '')
                epoch_df['repetition']   = getattr(config, 'rep', None)

                test_results = pd.concat((test_results, epoch_df), ignore_index=True)

                test_loss[ts][0]           = epoch_te_loss
                test_count_num_loss[ts][0] = epoch_te_num_loss
                test_acc_count[ts][0]      = te_accuracy
                test_sh_loss[ts][0]        = epoch_te_sh_loss
                test_count_map_loss[ts][0], test_full_map_loss[ts][0] = epoch_te_map_loss
                test_acc_map[ts][0]        = te_map_acc
                confs[0][ts] = conf

            print(f'Before Training:')
            print(f'Train (Count/Dist/All) Num Loss={train_count_num_loss[0]:.4}/{train_dist_num_loss[0]:.4}/{train_all_num_loss[0]:.4} \t Accuracy={train_acc_count[0]:.3}%/{train_acc_dist[0]:.3}%/{train_acc_all[0]:.3}')
            print(f'Train (Count/Dist/All) Map Loss={train_count_map_loss[0]:.4}/{train_dist_map_loss[0]:.4}/{train_full_map_loss[0]:.4}')
            print(f'Test (Count/Dist/All) Num Loss={test_count_num_loss[-1][0]:.4}/{test_dist_num_loss[-1][0]:.4}/{test_all_num_loss[-1][0]:.4} \t Accuracy={test_acc_count[-1][0]:.3}%/{test_acc_dist[-1][0]:.3}%/{test_acc_all[-1][0]:.3}')
            print(f'Test (Count/Dist/All) Map Loss={test_count_map_loss[-1][0]:.4}/{test_dist_map_loss[-1][0]:.4}/{test_full_map_loss[-1][0]:.4}')
            
            savethisep = False
            threshold = 26 # 1 greater than the checkpoint we actually want because this is at the beginning of the loop atfer ep has incremented (but no additional training has occurred)
            if config.save_act:
                print('Saving untrained activations...')
                self.save_activations(self.model, self.test_loaders, base_name + '_init', config)
            

        # ======================
        # ===== TRAIN LOOP =====
        # ======================
        
        tr_accuracy = 0
        for ep in range(1, n_epochs + 1):

            if counting or map_only:
                ep_tr_loss, tr_num_loss, tr_acc, _, tr_map_loss, tr_map_f1, tr_percls_acc, tr_percls_loss, tr_percls_map_strict, tr_percls_map_prec, tr_percls_map_recall, \
                tr_percls_map_spec, tr_present_loss, tr_absent_loss, tr_overall_acc, tr_presence_acc, tr_absence_acc, tr_shape_jaccard, \
                tr_strict_acc, tr_mean_per_shape_acc, tr_mean_per_location_acc = self.train(self.train_loader, ep)

                train_loss[ep]           = ep_tr_loss
                train_count_num_loss[ep] = tr_num_loss
                train_acc_count[ep]      = tr_acc

                train_count_map_loss[ep] = tr_map_loss                     
                train_acc_map[ep]        = tr_map_f1   

                train_percls_acc[ep]     = tr_percls_acc
                train_percls_loss[ep]    = tr_percls_loss
                # train_percls_strict_acc[ep]  = tr_percls_map_strict
                # train_percls_precision[ep]   = tr_percls_map_prec
                # train_percls_recall[ep]      = tr_percls_map_recall
                # train_percls_specificity[ep] = tr_percls_map_spec
                train_present_loss[ep]       = tr_present_loss
                train_absent_loss[ep]        = tr_absent_loss

                train_overall_acc[ep]       = tr_overall_acc
                train_presence_acc[ep]      = tr_presence_acc
                train_absence_acc[ep]       = tr_absence_acc
                train_shape_jaccard[ep]    = tr_shape_jaccard
                train_strict_acc[ep]            = tr_strict_acc
                train_mean_per_shape_acc[ep]    = tr_mean_per_shape_acc
                train_mean_per_location_acc[ep] = tr_mean_per_location_acc

                # train_acc_map[ep]        = -1
                # train_sh_loss[ep]        = -1
                # train_count_map_loss[ep] = -1
                # train_full_map_loss[ep]  = -1
                # train_dist_map_loss[ep]  = -1

                # Evaluate all TEST sets
                for ts, test_loader in enumerate(self.test_loaders):
                    te_loss, te_num_loss, te_acc, _, te_map_loss, epoch_df, conf, te_map_f1, te_percls_acc, te_percls_loss, te_percls_map_strict, te_percls_map_prec, \
                    te_percls_map_recall, te_percls_map_spec, te_present_loss, te_absent_loss, te_overall_acc, te_presence_acc, te_absence_acc, te_shape_jaccard, \
                    te_strict_acc, te_mean_per_shape_acc, te_mean_per_location_acc = \
                        self.test(test_loader, ep)

                    epoch_df['train shapes'] = str(getattr(config, 'train_shapes', ''))
                    epoch_df['pair group'] = str(getattr(config, 'pair_group', ''))
                    epoch_df['test shapes']  = str(getattr(test_loader, 'shapes', ''))
                    epoch_df['test lums']    = str(getattr(test_loader, 'lums', ''))
                    epoch_df['testset']      = getattr(test_loader, 'testset', '')
                    epoch_df['viewing']      = getattr(test_loader, 'viewing', '')
                    epoch_df['repetition']   = getattr(config, 'rep', None)
                    test_results = pd.concat((test_results, epoch_df), ignore_index=True)

                    test_count_num_loss[ts][ep] = te_num_loss
                    test_acc_count[ts][ep]      = te_acc

                    test_count_map_loss[ts][ep] = te_map_loss              
                    test_acc_map[ts][ep]        = te_map_f1                 
                    test_loss[ts][ep]           = te_loss
                    test_sh_loss[ts][ep]        = -1

                    test_percls_acc[ts][ep]     = te_percls_acc
                    test_percls_loss[ts][ep]    = te_percls_loss
                    # test_percls_strict_acc[ts][ep]  = te_percls_map_strict
                    # test_percls_precision[ts][ep]   = te_percls_map_prec
                    # test_percls_recall[ts][ep]      = te_percls_map_recall
                    # test_percls_specificity[ts][ep] = te_percls_map_spec
                    test_present_loss[ts][ep]       = te_present_loss
                    test_absent_loss[ts][ep]        = te_absent_loss

                    test_overall_acc[ts][ep]       = te_overall_acc
                    test_presence_acc[ts][ep]      = te_presence_acc
                    test_absence_acc[ts][ep]       = te_absence_acc
                    test_shape_jaccard[ts][ep]    = te_shape_jaccard
                    test_strict_acc[ts][ep]            = te_strict_acc
                    test_mean_per_shape_acc[ts][ep]    = te_mean_per_shape_acc
                    test_mean_per_location_acc[ts][ep] = te_mean_per_location_acc

                    confs[ep][ts] = conf

                    # test_acc_map[ts][ep]        = -1
                    # test_count_map_loss[ts][ep] = -1
                    # test_full_map_loss[ts][ep]  = -1
                    # test_loss[ts][ep]           = te_loss
                    # test_sh_loss[ts][ep]        = -1
                    # confs[ep][ts] = conf

                # print(f'Epoch {ep}. LR={self.optimizer.param_groups[0]["lr"]:.4}')
                # print(f'Train Loss={train_loss[ep]:.4f}  Accuracy={train_acc_count[ep]:.2f}%')
                # print(f'Test Val Loss={test_count_num_loss[0][ep]:.4f}  Accuracy={test_acc_count[0][ep]:.2f}%')
                # print(f'Test OOD (Pairs/Lum/Both) Loss='
                #     f'{test_count_num_loss[1][ep]:.4f}/{test_count_num_loss[2][ep]:.4f}/{test_count_num_loss[3][ep]:.4f} '
                #     f' Accuracy='
                #     f'{test_acc_count[1][ep]:.2f}%/{test_acc_count[2][ep]:.2f}%/{test_acc_count[3][ep]:.2f}%')

                print(f'Epoch {ep}. LR={self.optimizer.param_groups[0]["lr"]:.4}')
                train_line = f'Train:  Loss={train_loss[ep]:.4f}  '
                if counting:
                    train_line += f'CountAcc={train_acc_count[ep]:.2f}%  NumLoss={train_count_num_loss[ep]:.4f}  '
                train_line += (f'MapLoss={train_count_map_loss[ep]:.4f}  MapF1={train_acc_map[ep]:.2f}%  '
                    f'OverallAcc={train_overall_acc[ep]:.3f}  PresenceAcc={train_presence_acc[ep]:.5f}  '
                    f'AbsenceAcc={train_absence_acc[ep]:.5f}  StrictAcc={train_strict_acc[ep]:.3f}')
                print(train_line)
                if getattr(config, 'curriculum', ''):
                    # curriculum mode: one test_loader per named OOD condition -- print all of them.
                    for ts, loader in enumerate(self.test_loaders):
                        print(f'  Test[{getattr(loader, "testset", ts)}]: MapLoss={test_count_map_loss[ts][ep]:.4f}  '
                            f'MapF1={test_acc_map[ts][ep]:.2f}%  OverallAcc={test_overall_acc[ts][ep]:.3f}  '
                            f'PresenceAcc={test_presence_acc[ts][ep]:.5f}  AbsenceAcc={test_absence_acc[ts][ep]:.5f}  '
                            f'StrictAcc={test_strict_acc[ts][ep]:.3f}')
                elif n_test_sets >= 1:
                    print(f'Val:    NumLoss={test_count_num_loss[0][ep]:.4f}  Acc={test_acc_count[0][ep]:.2f}%  '
                        f'MapLoss={test_count_map_loss[0][ep]:.4f}  MapF1={test_acc_map[0][ep]:.2f}%')
                if n_test_sets >= 4:
                    print(f'OOD:    NumLoss={test_count_num_loss[1][ep]:.4f}/{test_count_num_loss[2][ep]:.4f}/{test_count_num_loss[3][ep]:.4f}  '
                        f'Acc={test_acc_count[1][ep]:.2f}%/{test_acc_count[2][ep]:.2f}%/{test_acc_count[3][ep]:.2f}%  '
                        f'MapLoss={test_count_map_loss[1][ep]:.4f}/{test_count_map_loss[2][ep]:.4f}/{test_count_map_loss[3][ep]:.4f}  '  
                        f'MapF1={test_acc_map[1][ep]:.2f}%/{test_acc_map[2][ep]:.2f}%/{test_acc_map[3][ep]:.2f}%') 


            else:

                if tr_accuracy > threshold:
                    savethisep = True
                    threshold += 25 # This will be 51,76, and then 101 so we'll save at 51 and 76
                if savethisep:
                    # Save confusion
                    np.save(f'{config.results_dir}/confusion_at_{threshold-26}_{base_name}', confs[ep - 1])
                    if config.save_act and savethisep:
                        print(f'Saving activations at {threshold-26}% accuracy...')
                        self.save_activations(self.model, self.test_loaders, f'{base_name}_acc{threshold-26}', config)
                    savethisep = False
                epoch_timer = Timer()

                ###### TRAIN ######
                ep_tr_loss, ep_tr_num_loss, tr_accuracy, ep_tr_sh_loss, ep_tr_map_loss, map_acc = self.train(self.train_loader, ep)

                train_loss[ep]           = ep_tr_loss
                train_count_num_loss[ep] = ep_tr_num_loss
                train_acc_count[ep]      = tr_accuracy
                train_sh_loss[ep]        = ep_tr_sh_loss
                train_count_map_loss[ep], train_full_map_loss[ep] = ep_tr_map_loss
                train_acc_map[ep]        = map_acc

                ##### TEST ######
                for ts, test_loader in enumerate(self.test_loaders):
                    epoch_te_loss, epoch_te_num_loss, te_accuracy, epoch_te_sh_loss, epoch_te_map_loss, epoch_df, conf, te_map_acc = \
                        self.test(test_loader, ep)
                    
                    epoch_df['train shapes'] = str(getattr(config, 'train_shapes', ''))
                    epoch_df['pair group'] = str(getattr(config, 'pair_group', ''))
                    epoch_df['test shapes']  = str(getattr(test_loader, 'shapes', ''))
                    epoch_df['test lums']    = str(getattr(test_loader, 'lums', ''))
                    epoch_df['testset']      = getattr(test_loader, 'testset', '')
                    epoch_df['viewing']      = getattr(test_loader, 'viewing', '')
                    epoch_df['repetition']   = getattr(config, 'rep', None)
                    test_results = pd.concat((test_results, epoch_df), ignore_index=True)

                    test_loss[ts][ep]           = epoch_te_loss
                    test_count_num_loss[ts][ep] = epoch_te_num_loss
                    test_acc_count[ts][ep]      = te_accuracy
                    test_sh_loss[ts][ep]        = epoch_te_sh_loss
                    test_count_map_loss[ts][ep], test_full_map_loss[ts][ep] = epoch_te_map_loss
                    test_acc_map[ts][ep]        = te_map_acc
                    test_losses = (test_loss, test_count_num_loss, test_count_map_loss, test_sh_loss)
                    test_accs = (test_acc_count, test_acc_map)
                    confs[ep][ts] = conf

                if not ep % 10 or ep == n_epochs - 1 or ep==1:
                    train_num_losses = (train_count_num_loss, train_dist_num_loss, train_all_num_loss)
                    train_map_losses = (train_count_map_loss, train_dist_map_loss, train_full_map_loss)
                    train_accs = (train_acc_count, train_acc_dist, train_acc_all, train_acc_map)
                    train_losses = (train_num_losses, train_map_losses, train_sh_loss)

                epoch_timer.stop_timer()
                if isinstance(test_loss, list) and len(test_loss) > 3:
                    print(f'Epoch {ep}. LR={self.optimizer.param_groups[0]["lr"]:.4}')
                    print(f'Train Loss={train_loss[ep]:.4} \t Accuracy={train_acc_count[ep]:.3}% \t Map F1={train_acc_map[ep]:.3}%' )
                    if config.human_sim:
                        print(f'Test Val (Free/Fixed) Loss={test_count_num_loss[0][ep]:.4}/{test_count_num_loss[1][ep]:.4} \t Accuracy={test_acc_count[0][ep]:.3}%/{test_acc_count[1][ep]:.3}%')
                        print(f'Test OOD (Free/Fixed) Loss={test_count_num_loss[2][ep]:.4}/{test_count_num_loss[3][ep]:.4} \t Accuracy={test_acc_count[2][ep]:.3}%/{test_acc_count[3][ep]:.3}%')
                        if config.use_loss != 'num':
                            print(f'Test Val (Free/Fixed) Map Loss={test_count_map_loss[0][ep]:.4}/{test_count_map_loss[1][ep]:.4} ')
                            print(f'Test OOD (Free/Fixed) Map Loss={test_count_map_loss[2][ep]:.4}/{test_count_map_loss[3][ep]:.4} ')
                        if config.learn_shape:
                            print(f'Test Val (Free/Fixed) Shape Loss={test_sh_loss[0][ep]:.4}/{test_sh_loss[1][ep]:.4} ')
                            print(f'Test OOD (Free/Fixed) Shape Loss={test_sh_loss[2][ep]:.4}/{test_sh_loss[3][ep]:.4} ')
                    else:
                        print(f'Test Val Loss={test_count_num_loss[0][ep]:.4} \t Accuracy={test_acc_count[0][ep]:.3}%')
                        print(f'Test OOD (Shape/Lum/Both) Loss={test_count_num_loss[1][ep]:.4}/{test_count_num_loss[2][ep]:.4}/{test_count_num_loss[3][ep]:.4} \t Accuracy={test_acc_count[1][ep]:.3}%/{test_acc_count[2][ep]:.3}%/{test_acc_count[3][ep]:.3}%')
                        if config.use_loss != 'num':
                            print(f'Test Val Map Loss={test_count_map_loss[0][ep]:.4}')
                            print(f'Test OOD (Shape/Lum/Both) Map Loss={test_count_map_loss[1][ep]:.4}/{test_count_map_loss[2][ep]:.4}/{test_count_map_loss[3][ep]:.4} ')
                        if config.learn_shape:
                            print(f'Test Val Shape Loss={test_sh_loss[0][ep]:.4}')
                            print(f'Test OOD (Shape/Lum/Both) Shape Loss={test_sh_loss[1][ep]:.4}/{test_sh_loss[2][ep]:.4}/{test_sh_loss[3][ep]:.4} ')
                elif isinstance(test_loss, list) and len(test_loss) == 2:
                    print(f'Train Loss={train_loss[ep]:.4} \t Accuracy={train_acc_count[ep]:.3}% \t Map F1={train_acc_map[ep]:.3}%' )
                    print(f'Test Diff Loss={test_count_num_loss[0][ep]:.4} \t Accuracy={test_acc_count[0][ep]:.3}%')
                    print(f'Test Same Loss={test_count_num_loss[1][ep]:.4} \t Accuracy={test_acc_count[1][ep]:.3}%')

        # Save network activations
        if config.save_act:
            print('Saving activations...')
            self.save_activations(self.model, self.test_loaders, base_name + '_trained', config)


        # ==========================
        # ===== Pack & return  =====
        # ==========================
        train_num_losses = (train_count_num_loss, train_dist_num_loss, train_all_num_loss)
        train_map_losses = (train_count_map_loss, train_dist_map_loss, train_full_map_loss)
        train_losses     = (train_num_losses, train_map_losses, train_sh_loss)
        train_accs       = (train_acc_count, train_acc_dist, train_acc_all)

        test_num_losses = (test_count_num_loss, test_dist_num_loss, test_all_num_loss)
        test_map_losses = (test_count_map_loss, test_dist_map_loss, test_full_map_loss)
        test_losses     = (test_num_losses, test_map_losses, test_sh_loss)
        test_accs       = (test_acc_count, test_acc_map, test_acc_dist, test_acc_all)

        res_tr  = [train_losses, train_accs]
        res_te  = [test_losses, test_accs, confs, test_results]

        if counting or map_only:
            per_shape_stats = (train_percls_loss,
                train_percls_acc,
                train_present_loss,
                train_absent_loss,
                train_overall_acc,
                train_presence_acc,
                train_absence_acc,
                train_shape_jaccard,
                train_strict_acc,
                train_mean_per_shape_acc,
                train_mean_per_location_acc,
                test_percls_loss,
                test_percls_acc,
                test_present_loss,
                test_absent_loss,
                test_overall_acc,
                test_presence_acc,
                test_absence_acc,
                test_shape_jaccard,
                test_strict_acc,
                test_mean_per_shape_acc,
                test_mean_per_location_acc,
            )
            results_list = res_tr + res_te + [per_shape_stats]
        else:
            results_list = res_tr + res_te

        return self.model, results_list

        # res_tr  = [train_losses, train_accs]
        # res_te  = [test_losses, test_accs, confs, test_results]
        # results_list = res_tr + res_te
        # return self.model, results_list


    # def train_network_old(self):
    #     config = self.config
    #     base_name = config.base_name
    #     device = config.device
    #     avg_num_objects = config.max_num - ((config.max_num-config.min_num)/2)
    #     n_locs = config.grid**2
    #     weight_full = (n_locs - avg_num_objects)/ (avg_num_objects+2) # 9 for 9 locations
    #     weight_count = (n_locs - avg_num_objects)/ avg_num_objects
    #     pos_weight_count = torch.ones([n_locs], device=device) * weight_count
    #     pos_weight_full = torch.ones([n_locs], device=device) * weight_full
    #     self.criterion_bce_full = nn.BCEWithLogitsLoss(pos_weight=pos_weight_full)
    #     self.criterion_bce_count = nn.BCEWithLogitsLoss(pos_weight=pos_weight_count)
    #     self.criterion_bce_full_noreduce = nn.BCEWithLogitsLoss(pos_weight=pos_weight_full, reduction='none')
    #     self.criterion_bce_count_noreduce = nn.BCEWithLogitsLoss(pos_weight=pos_weight_count, reduction='none')

    #     n_epochs = config.n_epochs

    #     train_loss = np.zeros((n_epochs + 1,))
    #     # train_map_loss = np.zeros((n_epochs,))
    #     train_count_map_loss = np.zeros((n_epochs + 1,))
    #     train_dist_map_loss = np.zeros((n_epochs + 1,))
    #     train_full_map_loss = np.zeros((n_epochs + 1,))
    #     train_count_num_loss = np.zeros((n_epochs + 1,))
    #     train_dist_num_loss = np.zeros((n_epochs + 1,))
    #     train_all_num_loss = np.zeros((n_epochs + 1,))
    #     train_sh_loss = np.zeros((n_epochs + 1,))
    #     train_acc_count = np.zeros((n_epochs + 1,))
    #     train_acc_dist = np.zeros((n_epochs + 1,))
    #     train_acc_all = np.zeros((n_epochs + 1,))
    #     train_acc_map = np.zeros((n_epochs + 1,))
    #     # n_test_sets = len(config.test_shapes) * len(config.lum_sets)
    #     n_test_sets = len(self.test_loaders)
    #     test_loss = [np.zeros((n_epochs + 1,)) for _ in range(n_test_sets)]
    #     # test_map_loss = [np.zeros((n_epochs,)) for _ in range(n_test_sets)]
    #     test_full_map_loss = [np.zeros((n_epochs + 1,)) for _ in range(n_test_sets)]
    #     test_count_map_loss = [np.zeros((n_epochs + 1,)) for _ in range(n_test_sets)]
    #     test_dist_map_loss = [np.zeros((n_epochs + 1,)) for _ in range(n_test_sets)]
    #     test_count_num_loss = [np.zeros((n_epochs + 1,)) for _ in range(n_test_sets)]
    #     test_dist_num_loss = [np.zeros((n_epochs + 1,)) for _ in range(n_test_sets)]
    #     test_all_num_loss = [np.zeros((n_epochs + 1,)) for _ in range(n_test_sets)]
    #     test_sh_loss = [np.zeros((n_epochs + 1,)) for _ in range(n_test_sets)]
    #     test_acc_count = [np.zeros((n_epochs + 1,)) for _ in range(n_test_sets)]
    #     test_acc_map = [np.zeros((n_epochs + 1,)) for _ in range(n_test_sets)]
    #     test_acc_dist = [np.zeros((n_epochs + 1,)) for _ in range(n_test_sets)]
    #     test_acc_all = [np.zeros((n_epochs + 1,)) for _ in range(n_test_sets)]
    #     test_results = pd.DataFrame()
    #     confs = [[None for _ in self.test_loaders] for _ in range(n_epochs + 1)]

    #     ###### ASSESS PERFORMANCE BEFORE TRAINING #####
    #     ep_tr_loss, ep_tr_num_loss, tr_accuracy, ep_tr_sh_loss, ep_tr_map_loss, _, _, tr_map_acc = self.test(self.train_loader, 0)
    #     train_count_num_loss[0] = ep_tr_num_loss
    #     train_acc_count[0] = tr_accuracy
    #     train_acc_map[0] = tr_map_acc
    #     train_count_map_loss[0], train_full_map_loss[0] = ep_tr_map_loss
    #     train_loss[0] = ep_tr_loss  # optimized loss
    #     train_sh_loss[0] = ep_tr_sh_loss
    #     shape_lum = product(config.test_shapes, config.lum_sets)
    #     # for ts, (test_loader, (test_shapes, lums)) in enumerate(zip(self.test_loaders, shape_lum)):
    #     for ts, test_loader in enumerate(self.test_loaders):
    #         epoch_te_loss, epoch_te_num_loss, te_accuracy, epoch_te_sh_loss, epoch_te_map_loss, epoch_df, conf, te_map_acc = self.test(test_loader, 0)
    #         epoch_df['train shapes'] = str(config.train_shapes)
    #         # epoch_df['test shapes'] = str(test_shapes)
    #         # epoch_df['test lums'] = str(lums)
    #         epoch_df['test shapes'] = str(test_loader.shapes)
    #         epoch_df['test lums'] = str(test_loader.lums)
    #         epoch_df['testset'] = test_loader.testset
    #         epoch_df['viewing'] = test_loader.viewing
    #         epoch_df['repetition'] = config.rep
    #         test_results = pd.concat((test_results, epoch_df), ignore_index=True)
    #         test_count_num_loss[ts][0] = epoch_te_num_loss
    #         test_acc_count[ts][0] = te_accuracy
    #         test_acc_map[ts][0] = te_map_acc
    #         test_count_map_loss[ts][0], test_full_map_loss[ts][0] = epoch_te_map_loss
    #         test_loss[ts][0] = epoch_te_loss
    #         test_sh_loss[ts][0] = epoch_te_sh_loss
    #         confs[0][ts] = conf
    #     print(f'Before Training:')
    #     print(f'Train (Count/Dist/All) Num Loss={train_count_num_loss[0]:.4}/{train_dist_num_loss[0]:.4}/{train_all_num_loss[0]:.4} \t Accuracy={train_acc_count[0]:.3}%/{train_acc_dist[0]:.3}%/{train_acc_all[0]:.3}')
    #     print(f'Train (Count/Dist/All) Map Loss={train_count_map_loss[0]:.4}/{train_dist_map_loss[0]:.4}/{train_full_map_loss[0]:.4}')
    #     print(f'Test (Count/Dist/All) Num Loss={test_count_num_loss[-1][0]:.4}/{test_dist_num_loss[-1][0]:.4}/{test_all_num_loss[-1][0]:.4} \t Accuracy={test_acc_count[-1][0]:.3}%/{test_acc_dist[-1][0]:.3}%/{test_acc_all[-1][0]:.3}')
    #     print(f'Test (Count/Dist/All) Map Loss={test_count_map_loss[-1][0]:.4}/{test_dist_map_loss[-1][0]:.4}/{test_full_map_loss[-1][0]:.4}')
        
    #     savethisep = False
    #     threshold = 26 # 1 greater than the checkpoint we actually want because this is at the beginning of the loop atfer ep has incremented (but no additional training has occurred)
    #     if config.save_act:
    #         print('Saving untrained activations...')
    #         self.save_activations(self.model, self.test_loaders, base_name + '_init', config)
        
    #     tr_accuracy = 0
    #     for ep in range(1, n_epochs + 1):
    #         if tr_accuracy > threshold:
    #             savethisep = True
    #             threshold += 25 # This will be 51,76, and then 101 so we'll save at 51 and 76
    #         if savethisep:
    #             # Save confusion
    #             np.save(f'{results_dir}/confusion_at_{threshold-26}_{base_name}', confs[ep - 1])
    #             if config.save_act and savethisep:
    #                 print(f'Saving activations at {threshold-26}% accuracy...')
    #                 self.save_activations(self.model, self.test_loaders, f'{base_name}_acc{threshold-26}', config)
    #             savethisep = False
    #         epoch_timer = Timer()

    #         ###### TRAIN ######
    #         ep_tr_loss, ep_tr_num_loss, tr_accuracy, ep_tr_sh_loss, ep_tr_map_loss, map_acc = self.train(self.train_loader, ep)
    #         train_count_num_loss[ep] = ep_tr_num_loss
    #         train_acc_count[ep] = tr_accuracy
    #         train_count_map_loss[ep], train_full_map_loss[ep] = ep_tr_map_loss
    #         train_acc_map[ep] = map_acc
    #         train_loss[ep] = ep_tr_loss  # optimized loss
    #         train_sh_loss[ep] = ep_tr_sh_loss

    #         ##### TEST ######
           
    #         # shape_lum = product(config.test_shapes, config.lum_sets)
    #         for ts, test_loader in enumerate(self.test_loaders):
    #             epoch_te_loss, epoch_te_num_loss, te_accuracy, epoch_te_sh_loss, epoch_te_map_loss, epoch_df, conf, te_map_acc = self.test(test_loader, ep)
    #             epoch_df['train shapes'] = str(config.train_shapes)
    #             epoch_df['test shapes'] = str(test_loader.shapes)  # str(test_shapes)
    #             epoch_df['test lums'] = str(test_loader.lums)  # str(lums)
    #             epoch_df['testset'] = test_loader.testset
    #             epoch_df['viewing'] = test_loader.viewing
    #             epoch_df['repetition'] = config.rep
    #             test_results = pd.concat((test_results, epoch_df), ignore_index=True) # detailed 
                
    #             test_count_num_loss[ts][ep] = epoch_te_num_loss
    #             test_acc_count[ts][ep] = te_accuracy
    #             test_acc_map[ts][ep] = te_map_acc
    #             test_count_map_loss[ts][ep], test_full_map_loss[ts][ep] = epoch_te_map_loss
    #             test_loss[ts][ep] = epoch_te_loss
    #             test_sh_loss[ts][ep] = epoch_te_sh_loss
    #             test_losses = (test_loss, test_count_num_loss, test_count_map_loss, test_sh_loss)
    #             test_accs = (test_acc_count, test_acc_map)
    #             confs[ep][ts] = conf

    #         if not ep % 10 or ep == n_epochs - 1 or ep==1:
    #             train_num_losses = (train_count_num_loss, train_dist_num_loss, train_all_num_loss)
    #             train_map_losses = (train_count_map_loss, train_dist_map_loss, train_full_map_loss)
    #             train_accs = (train_acc_count, train_acc_dist, train_acc_all, train_acc_map)
    #             train_losses = (train_num_losses, train_map_losses, train_sh_loss)
    #             # self.plot_performance(test_results, train_losses, train_accs, confs[ep], ep + 1, config)
    #             # self.plot_performance_quick(test_losses, test_accs, train_losses, train_accs, confs[ep], ep + 1, config)
    #         epoch_timer.stop_timer()
    #         if isinstance(test_loss, list) and len(test_loss) > 3:
    #             print(f'Epoch {ep}. LR={self.optimizer.param_groups[0]["lr"]:.4}')
    #             # print(f'Train (Count/Dist/All) Num Loss={train_count_num_loss[ep]:.4}/{train_dist_num_loss[ep]:.4}/{train_all_num_loss[ep]:.4} \t Accuracy={train_acc_count[ep]:.3}%/{train_acc_dist[ep]:.3}%/{train_acc_all[ep]:.3}')
    #             # Shape loss: {train_sh_loss[ep]:.4}')
    #             # print(f'Train (Count/Dist/All) Map Loss={train_count_map_loss[ep]:.4}/{train_dist_map_loss[ep]:.4}/{train_full_map_loss[ep]:.4}')
    #             # print(f'Test (Count/Dist/All) Num Loss={test_count_num_loss[-2][ep]:.4}/{test_dist_num_loss[-2][ep]:.4}/{test_all_num_loss[-2][ep]:.4} \t Accuracy={test_acc_count[-2][ep]:.3}%/{test_acc_dist[-2][ep]:.3}%/{test_acc_all[-2][ep]:.3}')
    #             # print(f'Test (Count/Dist/All) Map Loss={test_count_map_loss[-2][ep]:.4}/{test_dist_map_loss[-2][ep]:.4}/{test_full_map_loss[-2][ep]:.4}')
    #             # -2 to get ood_free
    #             print(f'Train Loss={train_loss[ep]:.4} \t Accuracy={train_acc_count[ep]:.3}% \t Map F1={train_acc_map[ep]:.3}%' )
    #             if config.human_sim:
    #                 print(f'Test Val (Free/Fixed) Loss={test_count_num_loss[0][ep]:.4}/{test_count_num_loss[1][ep]:.4} \t Accuracy={test_acc_count[0][ep]:.3}%/{test_acc_count[1][ep]:.3}%')
    #                 print(f'Test OOD (Free/Fixed) Loss={test_count_num_loss[2][ep]:.4}/{test_count_num_loss[3][ep]:.4} \t Accuracy={test_acc_count[2][ep]:.3}%/{test_acc_count[3][ep]:.3}%')
    #                 if config.use_loss != 'num':
    #                     print(f'Test Val (Free/Fixed) Map Loss={test_count_map_loss[0][ep]:.4}/{test_count_map_loss[1][ep]:.4} ')
    #                     print(f'Test OOD (Free/Fixed) Map Loss={test_count_map_loss[2][ep]:.4}/{test_count_map_loss[3][ep]:.4} ')
    #                 if config.learn_shape:
    #                     print(f'Test Val (Free/Fixed) Shape Loss={test_sh_loss[0][ep]:.4}/{test_sh_loss[1][ep]:.4} ')
    #                     print(f'Test OOD (Free/Fixed) Shape Loss={test_sh_loss[2][ep]:.4}/{test_sh_loss[3][ep]:.4} ')
    #             else:
    #                 print(f'Test Val Loss={test_count_num_loss[0][ep]:.4} \t Accuracy={test_acc_count[0][ep]:.3}%')
    #                 print(f'Test OOD (Shape/Lum/Both) Loss={test_count_num_loss[1][ep]:.4}/{test_count_num_loss[2][ep]:.4}/{test_count_num_loss[3][ep]:.4} \t Accuracy={test_acc_count[1][ep]:.3}%/{test_acc_count[2][ep]:.3}%/{test_acc_count[3][ep]:.3}%')
    #                 if config.use_loss != 'num':
    #                     print(f'Test Val Map Loss={test_count_map_loss[0][ep]:.4}')
    #                     print(f'Test OOD (Shape/Lum/Both) Map Loss={test_count_map_loss[1][ep]:.4}/{test_count_map_loss[2][ep]:.4}/{test_count_map_loss[3][ep]:.4} ')
    #                 if config.learn_shape:
    #                     print(f'Test Val Shape Loss={test_sh_loss[0][ep]:.4}')
    #                     print(f'Test OOD (Shape/Lum/Both) Shape Loss={test_sh_loss[1][ep]:.4}/{test_sh_loss[2][ep]:.4}/{test_sh_loss[3][ep]:.4} ')
    #         elif isinstance(test_loss, list) and len(test_loss) == 2:
    #             print(f'Train Loss={train_loss[ep]:.4} \t Accuracy={train_acc_count[ep]:.3}% \t Map F1={train_acc_map[ep]:.3}%' )
    #             print(f'Test Diff Loss={test_count_num_loss[0][ep]:.4} \t Accuracy={test_acc_count[0][ep]:.3}%')
    #             print(f'Test Same Loss={test_count_num_loss[1][ep]:.4} \t Accuracy={test_acc_count[1][ep]:.3}%')
    #         # else:
    #         #     print(f'Epoch {ep}. LR={optimizer.param_groups[0]["lr"]:.4} \t (Train/Test) Num Loss={train_num_loss[ep]:.4}/{test_num_loss[ep]:.4}/ \t Accuracy={train_acc[ep]:.3}%/{test_acc[ep]:.3}% \t Shape loss: {train_sh_loss[ep]:.5} \t Map loss: {train_map_loss[ep]:.5}')
        
    #     # Save network activations
    #     if config.save_act:
    #         print('Saving activations...')
    #         self.save_activations(self.model, self.test_loaders, base_name + '_trained', config)

    #     train_num_losses = (train_count_num_loss, train_dist_num_loss, train_all_num_loss)
    #     train_map_losses = (train_count_map_loss, train_dist_map_loss, train_full_map_loss)
    #     train_losses = (train_num_losses, train_map_losses, train_sh_loss)
    #     train_accs = (train_acc_count, train_acc_dist, train_acc_all)
    #     test_num_losses = (test_count_num_loss, test_dist_num_loss, test_all_num_loss)
    #     test_map_losses = (test_count_map_loss, test_dist_map_loss, test_full_map_loss)
    #     test_losses = (test_num_losses, test_map_losses, test_sh_loss)
    #     test_accs = (test_acc_count, test_acc_map, test_acc_dist, test_acc_all)

    #     # res_tr  = [train_loss, train_acc, train_num_loss, train_sh_loss, train_full_map_loss, train_count_map_loss]
    #     # res_te = [test_loss, test_acc, test_num_loss, test_sh_loss, test_full_map_loss, test_count_map_loss, confs, test_results]
    #     res_tr = [train_losses, train_accs]
    #     res_te = [test_losses, test_accs,  confs, test_results]
    #     results_list = res_tr + res_te
    #     return self.model, results_list
    
    @torch.no_grad()
    def test(self, loader, ep):
        self.model.eval()
        config = self.config
        device = config.device
        counting = (getattr(config, 'head', 'relational') == 'counting')
        map_only = (getattr(config, 'head', 'relational') == 'map')

        test_results = pd.DataFrame()
        epoch_loss = 0.0

        # Relational accumulators
        n_correct = 0
        f1_sum = 0.0
        count_map_epoch_loss = 0.0
        shape_epoch_loss = 0
        num_epoch_loss = 0
        confusion_matrix = None

        # Counting accumulators
        strict_correct_sum = 0
        if counting or map_only:
            print("COUNTING HEAD" if counting else "MAP-ONLY HEAD")
            C = self.n_shapes
            percls_acc_sum  = torch.zeros(C, dtype=torch.float32)
            percls_loss_sum = torch.zeros(C, dtype=torch.float32)
            acc_sum = 0.0
            n_batches = 0
            epoch_num_loss, epoch_map_loss, epoch_acc_list, map_f1_list = [], [], [], []  
            percls_losses_accum, percls_acc_accum, percls_strict_acc_accum, percls_prec_accum, percls_recall_accum, percls_spec_accum = [], [], [], [], [], [] 
            present_loss_accum, absent_loss_accum = [], []
            overall_acc_accum, presence_acc_accum, absence_acc_accum, shape_jaccard_accum = [], [], [], []
            strict_acc_accum, mean_per_shape_acc_accum, mean_per_location_acc_accum = [], [], []

            #epoch_df, conf = pd.DataFrame(), None

        for i, batch in enumerate(loader):
            (ind, input, target, num_dist, all_loc, shape_label, pass_count, *extra) = batch
            input = input.to(device)
            all_loc = all_loc.to(device)
            n_real_glimpses = extra[-1].to(device) if extra else None

            # forward all glimpses, use last-step outputs (as before)
            hidden = self.model.initHidden(input.shape[0]).to(device)
            n_glimpses = input.shape[1]
            last_pred_num   = None
            last_map_logits = None
            # --timesteps=variable pads every sequence to n_glimpses by repeating the last real
            # glimpse; a GRU doesn't freeze under a repeated input (its hidden state keeps
            # evolving), so always reading out the final step is NOT equivalent to reading it at
            # the real stopping point. real_idx is that real stopping point per example (clamped
            # to valid range; equals n_glimpses-1 for every example under --timesteps=fixed, a
            # no-op there). map_at_real_idx captures each example's own map logits the moment its
            # own loop index reaches real_idx, rather than whatever the last iteration leaves.
            if n_real_glimpses is not None:
                real_idx = (n_real_glimpses.clamp(min=1, max=n_glimpses) - 1)
            else:
                real_idx = torch.full((input.shape[0],), n_glimpses - 1, device=device, dtype=torch.long)
            map_at_real_idx = None

            for t in range(n_glimpses):
                pred_num, pred_shape, map, hidden, _, _, _= self.model(input[:, t, :], hidden)
                # print('last_pred_num:', pred_num)
                # print('last_map_logits:', map)
                last_pred_num   = pred_num
                last_map_logits = map
                is_real_step = (real_idx == t).view(-1, *([1] * (map.dim() - 1)))
                map_at_real_idx = map.clone() if map_at_real_idx is None else torch.where(is_real_step, map, map_at_real_idx)

                shape_loss = 0
                if config.learn_shape:
                    shape_loss_mse = criterion_mse(pred_shape, shape_label[:, t, :])#*10
                    # shape_loss_ce = criterion(pred_shape, shape_label[:, t, :])
                    shape_loss += shape_loss_mse #+ shape_loss_ce
            last_map_logits = map_at_real_idx

            if counting or map_only:
                # count_targets = target.to(device)  # (B, C) ints in 0..K, from loader
                # (num_loss_scalar, per_sample_ce, per_class_loss, per_class_acc,
                # acc, pred_counts) = self._countvec_losses_and_metrics(last_pred_num, count_targets)

                # MAP BCE (shared by 'counting' and 'map' heads)
                (map_loss, map_f1, per_shape_loss, per_shape_map_acc, per_shape_map_strict_acc, per_shape_precision,
                 per_shape_recall, per_shape_spec, present_loss, absent_loss) = (
                    self._presence_map_loss_and_f1(last_map_logits, all_loc) if self.map_head_type == "presence"
                    else self._map_loss_bce_ce_and_f1(last_map_logits, all_loc))

                if self.map_head_type == "presence":
                    # presence_logit (BCE-trained) and value_logits (CE-trained) are never on a
                    # comparable scale, so decide presence/value in the same two stages the loss
                    # does, rather than a single argmax across all channels (compute_map_metrics).
                    pred_shape_map = self._presence_pred_shape_map(last_map_logits)
                    batch_metrics = compute_map_metrics_from_pred_map(
                        pred_shape_map,
                        all_loc.detach().cpu().numpy(),
                        absence_class=0,
                    )
                else:
                    logits_for_metrics = self._map_logits_for_metrics(last_map_logits)
                    fn = "sigmoid" if self.map_mode == "bce" else "softmax"
                    batch_metrics = compute_map_metrics(
                        logits_for_metrics.cpu().numpy(),
                        all_loc.detach().cpu().numpy(),
                        linkfunction=fn,
                        absence_class=0,  # this pipeline encodes absence as class 0, not the last class (see loaders.py)
                    )

                overall_acc = batch_metrics["overall_accuracy"]
                presence_acc = batch_metrics["presence_accuracy"]
                absence_acc = batch_metrics["absence_accuracy"]
                shape_jaccard = batch_metrics["shape_presence_jaccard"]
                strict_acc = batch_metrics["strict_accuracy"]
                mean_per_shape_acc = batch_metrics["mean_per_shape_accuracy"]
                mean_per_location_acc = batch_metrics["mean_per_location_accuracy"]

                # print('map_loss', map_loss)
                # print('per_shape_loss', per_shape_loss)

                # NUM CE -- only meaningful when a count readout exists ('counting' head).
                # The 'map' head has no count readout, so there's nothing to compute a
                # count loss/accuracy/strict-correctness from; use inert placeholders.
                if counting:
                    if self.count_mode=='total':  # total [B]
                        num_loss, acc, pred_counts = self._totalcount_ce_loss_and_acc(last_pred_num, target.to(device).long())
                        strict_correct = pred_counts.eq(target.to(device)).cpu().numpy()    # shape [B]
                    elif self.count_mode=='per_shape':  # per-shape [B,S]
                        (num_loss, per_sample_ce, per_class_loss,
                        per_class_acc, acc_ratio, pred_counts) = self._countvec_losses_and_metrics(last_pred_num, target.to(device).long())
                        acc = acc_ratio * 100.0

                        # strict per-sample correctness (exact count vector match)
                        strict_correct = (pred_counts == target.to(device)).all(dim=1).cpu().numpy()  # (B,)
                        strict_correct_sum += strict_correct.sum()
                else:  # map_only
                    num_loss = torch.zeros((), device=device)
                    acc = float('nan')
                    pred_counts = None
                    strict_correct = None

                epoch_num_loss.append(num_loss.item())
                epoch_map_loss.append(map_loss.item())
                epoch_acc_list.append(acc)

                map_f1_list.append(map_f1)

                percls_losses_accum.append(per_shape_loss)
                percls_acc_accum.append(per_shape_map_acc)
                percls_strict_acc_accum.append(per_shape_map_strict_acc)
                percls_prec_accum.append(per_shape_precision)
                percls_recall_accum.append(per_shape_recall)
                percls_spec_accum.append(per_shape_spec)
                present_loss_accum.append(present_loss)
                absent_loss_accum.append(absent_loss)

                overall_acc_accum.append(overall_acc)
                presence_acc_accum.append(presence_acc)
                absence_acc_accum.append(absence_acc)
                shape_jaccard_accum.append(shape_jaccard)
                strict_acc_accum.append(strict_acc)
                mean_per_shape_acc_accum.append(mean_per_shape_acc)
                mean_per_location_acc_accum.append(mean_per_location_acc)

                #percls_acc_accum.append(per_class_acc.detach().cpu())

                # # epoch scalars
                # epoch_loss += float(num_loss_scalar.item())
                # percls_acc_sum  += per_class_acc.cpu()
                # percls_loss_sum += per_class_loss.cpu()
                # acc_sum   += acc
                # n_batches += 1

                # ---- batch_results ----
                batch_results = pd.DataFrame()
                if counting:
                    #batch_results['pass count']      = pass_count.detach().cpu().numpy()
                    batch_results['correct']         = strict_correct.astype(bool)
                    batch_results['predicted']       = pred_counts.detach().cpu().tolist()
                    batch_results['true']            = target.to(device).detach().cpu().tolist()
                # map_only: no count prediction to log -- 'correct'/'predicted'/'true' columns
                # are simply omitted rather than filled with meaningless placeholders.
                if ep == 0 or ep == self.config.n_epochs:
                    batch_results['map logits'] = last_map_logits.detach().cpu().tolist()
                    batch_results['map targets'] = all_loc.detach().cpu().tolist()
                else:
                    batch_results['map logits'] = None
                    batch_results['map targets'] = None
                # batch_results['map logits']      = last_map_logits.detach().cpu().numpy().tolist()
                # batch_results['map targets']     = all_loc.to(device).detach().cpu().numpy().tolist()
                # batch_results['loss']            = per_sample_ce.detach().cpu().numpy()   # per-sample CE
                # batch_results['full map loss']   = -1
                # batch_results['count map loss']  = -1
                # batch_results['shape map loss']  = float(per_shape_loss.mean().item())
                per_shape_vals = per_shape_loss.detach().cpu().tolist()  # shape [S]
                #batch_results['shape map loss'] = per_shape_vals         # stores the whole vector
                for s, val in enumerate(per_shape_vals):
                    batch_results[f'shape_map_loss_{s}'] = val


                batch_results['full map loss']   = map_loss.detach().cpu().numpy()
                batch_results['num loss']        = num_loss.detach().cpu().numpy() # per-sample CE in per_shape case
                batch_results['shape loss']      = -1
                batch_results['epoch']           = ep
                # batch_results['pred_counts']     = pred_counts.detach().cpu().tolist()
                # batch_results['true_counts']     = target.to(device).detach().cpu().tolist()

                test_results = pd.concat((test_results, batch_results))

                if counting and self.config.count_mode == 'total':
                    confusion_matrix = self.update_confusion(target, pred_counts, num_dist, confusion_matrix)

            else:
                # ===== RELATIONAL HEAD =====
                losses, pred = self.get_losses(
                    pred_num,
                    target.to(device),
                    map, 
                    all_loc,
                    ep,
                    noreduce=True
                )
                loss, num_loss, map_loss, map_loss_to_add = losses

                if config.learn_shape:
                    shape_loss /= n_glimpses
                    loss += shape_loss
                    shape_epoch_loss += shape_loss.item()
                else:
                    shape_epoch_loss += -1

                batch_results = pd.DataFrame()
                correct = pred.eq(target.view_as(pred))
                batch_results['pass count']      = pass_count.detach().cpu().numpy()
                batch_results['correct']         = correct.cpu().numpy()
                batch_results['predicted']       = pred.detach().cpu().numpy()
                batch_results['true']            = target.detach().cpu().numpy()
                batch_results['loss']            = loss.detach().cpu().numpy()
                try:
                    batch_results['full map loss'] = map_loss.detach().cpu().numpy()
                except:
                    batch_results['full map loss'] = np.ones(loss.shape) * -1
                    batch_results['count map loss'] = np.ones(loss.shape) * -1
                batch_results['num loss']        = num_loss.detach().cpu().numpy()
                batch_results['shape loss']      = -1
                batch_results['epoch']           = ep
                test_results = pd.concat((test_results, batch_results))

                map_pred = torch.round(torch.sigmoid(map))
                correct_map = map_pred.eq(all_loc)*1.0
                positive = map_pred.eq(1.)*1.0
                true_positive = torch.logical_and(correct_map, positive) * 1.0
                precision = true_positive.sum(dim=0) / positive.sum(dim=0)
                true = all_loc.sum(dim=0)
                recall = true_positive.sum(dim=0)/true
                f1 = 2*((precision * recall)/(precision + recall)) 
                f1_sum += f1.nanmean().item()

                n_correct += pred.eq(target.view_as(pred)).sum().item()

                epoch_loss += loss.mean().item()
                num_epoch_loss += num_loss.mean().item()
                count_map_epoch_loss += map_loss_to_add
                if self.config.use_loss != 'map':
                    confusion_matrix = self.update_confusion(target, pred, num_dist, confusion_matrix)


        # ---- finalize epoch metrics ----
        if counting or map_only:

            ep_loss     = (np.mean(epoch_num_loss) + np.mean(epoch_map_loss))      
            ep_num_loss = np.mean(epoch_num_loss)                                     
            ep_map_loss = np.mean(epoch_map_loss)                                     
            ep_acc      = np.mean(epoch_acc_list)     

            map_f1_mean = float(np.mean(map_f1_list)) if map_f1_list else 0.0  

            to_np = lambda x: (x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x))
            ep_percls_map_loss = np.stack([to_np(x) for x in percls_losses_accum], axis=0).mean(axis=0)
            ep_percls_map_acc  = np.stack([to_np(x) for x in percls_acc_accum], axis=0).mean(axis=0)
            ep_percls_map_strict = np.stack([to_np(x) for x in percls_strict_acc_accum], axis=0).mean(axis=0)
            ep_percls_map_prec = np.stack([to_np(x) for x in percls_prec_accum], axis=0).mean(axis=0)
            ep_percls_map_recall = np.stack([to_np(x) for x in percls_recall_accum], axis=0).mean(axis=0)
            ep_percls_map_spec = np.stack([to_np(x) for x in percls_spec_accum], axis=0).mean(axis=0)  

            ep_overall_acc = np.mean(overall_acc_accum)
            ep_presence_acc = np.mean(presence_acc_accum)
            ep_absence_acc = np.mean(absence_acc_accum)
            ep_shape_jaccard = np.mean(shape_jaccard_accum)
            ep_strict_acc = np.mean(strict_acc_accum)
            ep_mean_per_shape_acc = np.mean(mean_per_shape_acc_accum)
            ep_mean_per_location_acc = np.mean(mean_per_location_acc_accum)

            ep_present_loss = np.mean(present_loss_accum)
            ep_absent_loss  = np.mean(absent_loss_accum)

            return (ep_loss, ep_num_loss, ep_acc, None,
                    ep_map_loss, test_results, confusion_matrix, map_f1_mean,
                    ep_percls_map_acc, ep_percls_map_loss, ep_percls_map_strict,
                    ep_percls_map_prec, ep_percls_map_recall, ep_percls_map_spec,
                    ep_present_loss, ep_absent_loss, ep_overall_acc, ep_presence_acc,
                    ep_absence_acc, ep_shape_jaccard, ep_strict_acc, ep_mean_per_shape_acc,
                    ep_mean_per_location_acc)
        
            # epoch_loss  /= max(1, n_batches)
            # percls_acc   = (percls_acc_sum  / max(1, n_batches)).numpy()
            # percls_loss  = (percls_loss_sum / max(1, n_batches)).numpy()
            # acc    = 100.0 * (acc_sum / max(1, n_batches))
            # strict_acc   = 100.0 * (strict_correct_sum / len(loader.dataset))
            # map_epoch_loss = (-1, -1)
            # map_f1 = -1
            # # Return shape mirrors the relational path where possible:
            # # (epoch_loss, num_epoch_loss, accuracy, shape_epoch_loss, map_epoch_loss, test_results, conf, map_f1)
            # return (epoch_loss, epoch_loss, strict_acc, -1, map_epoch_loss, test_results, None, map_f1,
            #         percls_acc, percls_loss)

        else:
            accuracy = 100. * (n_correct/len(loader.dataset))
            map_f1 = 100* (f1_sum/(len(loader)))

            
            epoch_loss /= len(loader)
            num_epoch_loss /= len(loader)
            if config.use_loss == 'num':
                count_map_epoch_loss /= len(loader)
            else:
                count_map_epoch_loss /= len(loader.dataset)
            map_epoch_loss = (count_map_epoch_loss, -1)
            shape_epoch_loss /= len(loader) 
            return (epoch_loss, num_epoch_loss, accuracy, shape_epoch_loss,
                    map_epoch_loss, test_results, confusion_matrix, map_f1)

    # @torch.no_grad()
    # def test_old(self, loader, ep):
    #     noreduce = True
    #     self.model.eval()
    #     config = self.config
    #     device = config.device
    #     n_correct = 0
    #     # correct_map  = 0
    #     f1_sum = 0
    #     epoch_loss = 0
    #     num_epoch_loss = 0
    #     count_map_epoch_loss = 0
    #     # count_map_epoch_loss = 0
    #     shape_epoch_loss = 0
    #     # if 'unique' in config.challenge:
    #     #     max_num = 3
    #     #     min_num = 1
    #     #     confusion_matrix = np.zeros((max_num, max_num))
    #     # else:
    #     #     confusion_matrix = np.zeros((self.nclasses-config.min_num, self.nclasses-config.min_num))
    #     confusion_matrix = None
    #     test_results = pd.DataFrame()
    #     # for i, (input, target, locations, shape_label, pass_count) in enumerate(loader):
    #     for i, (_, input, target, num_dist, all_loc, shape_label, pass_count, *extra) in enumerate(loader):
    #         input = input.to(device)
    #         input_dim = input.shape[0]
    #         n_glimpses = input.shape[1]
    #         batch_results = pd.DataFrame()
    #         hidden = self.model.initHidden(input_dim)
    #         hidden = hidden.to(device)

    #         for t in range(n_glimpses):
    #             pred_num, pred_shape, map, hidden, _, _ = self.model(input[:, t, :], hidden)
    #             shape_loss = 0
    #             if config.learn_shape:
    #                 shape_loss_mse = criterion_mse(pred_shape, shape_label[:, t, :])#*10
    #                 # shape_loss_ce = criterion(pred_shape, shape_label[:, t, :])
    #                 shape_loss += shape_loss_mse #+ shape_loss_ce

    #         losses, pred = self.get_losses(pred_num, target, map, all_loc, ep, noreduce)
    #         loss, num_loss, map_loss, map_loss_to_add = losses
    #         if config.learn_shape:
    #             shape_loss /= n_glimpses
    #             loss += shape_loss
    #             shape_epoch_loss += shape_loss.item()
    #         else:
    #             shape_epoch_loss += -1
    #         correct = pred.eq(target.view_as(pred))
    #         batch_results['pass count'] = pass_count.detach().cpu().numpy()
    #         batch_results['correct'] = correct.cpu().numpy()
    #         batch_results['predicted'] = pred.detach().cpu().numpy()
    #         batch_results['true'] = target.detach().cpu().numpy()
    #         batch_results['loss'] = loss.detach().cpu().numpy()
    #         try:
    #             # Somehow before it was like just the first column was going
    #             # into batch_results, so just map loss for the first out of
    #             # nine location, instead of the average over all locations.
    #             # batch_results['map loss'] = map_loss.mean(axis=1).detach().cpu().numpy()
    #             # batch_results['map loss'] = map_loss.mean(axis=1).detach().cpu().numpy()
    #             batch_results['full map loss'] = map_loss.detach().cpu().numpy()
    #             # batch_results['count map loss'] = count_map_loss.detach().cpu().numpy()
    #         except:
    #             # batch_results['map loss'] = np.ones(loss.shape) * -1
    #             batch_results['full map loss'] = np.ones(loss.shape) * -1
    #             batch_results['count map loss'] = np.ones(loss.shape) * -1
    #         batch_results['num loss'] = num_loss.detach().cpu().numpy()
    #         batch_results['shape loss'] = shape_loss.detach().cpu().numpy() if self.config.learn_shape else -1
    #         batch_results['epoch'] = ep
    #         test_results = pd.concat((test_results, batch_results))

    #         map_pred = torch.round(torch.sigmoid(map))
    #         correct_map = map_pred.eq(all_loc)*1.0
    #         positive = map_pred.eq(1.)*1.0
    #         true_positive = torch.logical_and(correct_map, positive) * 1.0
    #         precision = true_positive.sum(dim=0) / positive.sum(dim=0)
    #         true = all_loc.sum(dim=0)
    #         recall = true_positive.sum(dim=0)/true
    #         f1 = 2*((precision * recall)/(precision + recall)) 
    #         f1_sum += f1.nanmean().item()

    #         n_correct += pred.eq(target.view_as(pred)).sum().item()

    #         epoch_loss += loss.mean().item()
    #         num_epoch_loss += num_loss.mean().item()
    #         # if not isinstance(map_loss_to_add, int):
    #         #     map_loss_to_add = map_loss_to_add.item()
    #         count_map_epoch_loss += map_loss_to_add
    #         # class-specific analysis and confusion matrix
    #         # c = (pred.squeeze() == target)
    #         if self.config.use_loss != 'map':
    #             confusion_matrix = self.update_confusion(target, pred, num_dist, confusion_matrix)

    #     # These two lines should be the same
    #     # map_epoch_loss / len(loader.dataset)
    #     # test_results['map loss'].mean()
    #     accuracy = 100. * (n_correct/len(loader.dataset))
    #     # map_acc = 100 * (correct_map/(len(loader)))
    #     map_f1 = 100* (f1_sum/(len(loader)))

        
    #     epoch_loss /= len(loader)
    #     num_epoch_loss /= len(loader)
    #     # map_epoch_loss /= len(loader)
    #     if config.use_loss == 'num':
    #         # map_epoch_loss /= len(loader)
    #         count_map_epoch_loss /= len(loader)
    #     else:
    #         count_map_epoch_loss /= len(loader.dataset)
    #     map_epoch_loss = (count_map_epoch_loss, -1)
    #     shape_epoch_loss /= len(loader) #* n_glimpses
    #     return (epoch_loss, num_epoch_loss, accuracy, shape_epoch_loss,
    #             map_epoch_loss, test_results, confusion_matrix, map_f1)

    def train(self, loader, ep):
        self.model.train()
        noreduce = False
        config = self.config

        counting = (getattr(config, 'head', 'relational') == 'counting')
        map_only = (getattr(config, 'head', 'relational') == 'map')

        epoch_loss = 0.0
        correct_num = 0        # for relational
        map_f1_sum = 0.0       # for relational
        map_epoch_loss = 0.0   # for relational
        shape_epoch_loss = 0
        num_epoch_loss = 0
        

        if counting or map_only:
            C = self.n_shapes
            percls_acc_sum  = torch.zeros(C, dtype=torch.float32)
            percls_loss_sum = torch.zeros(C, dtype=torch.float32)
            acc_sum = 0.0
            n_batches = 0
            epoch_num_loss, epoch_map_loss, epoch_acc_list, map_f1_list = [], [], [], []
            percls_losses_accum, percls_acc_accum, percls_strict_acc_accum, percls_prec_accum, percls_recall_accum, percls_spec_accum = [], [], [], [], [], []
            present_loss_accum, absent_loss_accum = [], []
            overall_acc_acum, presence_acc_accum, absence_acc_accum, shape_jaccard_accum = [], [], [], []
            strict_acc_accum, mean_per_shape_acc_accum, mean_per_location_acc_accum = [], [], []

            percls_losses_accum = []

        for i, batch in enumerate(loader):
            (ind, input, target, num_dist, locations, shape_label, pass_count, *extra) = batch
            input = input.to(config.device)
            locations = locations.to(config.device)
            if isinstance(shape_label, torch.Tensor):
                shape_label = shape_label.to(config.device)
            n_real_glimpses = extra[-1].to(config.device) if extra else None

            n_glimpses = input.shape[1]
            # --timesteps=variable pads every sequence to n_glimpses by repeating the last real
            # glimpse. is_real marks which positions are real (True) vs. repeated padding (False),
            # built BEFORE any shuffle below from the real, pre-shuffle order (padding is always
            # appended at the end at generation time), then permuted by the SAME perm as input/
            # shape_label so it keeps tracking the real glimpses wherever shuffling moves them.
            if n_real_glimpses is not None:
                is_real = torch.arange(n_glimpses, device=config.device).unsqueeze(0) < n_real_glimpses.clamp(min=1, max=n_glimpses).unsqueeze(1)
            else:
                is_real = torch.ones(input.shape[0], n_glimpses, dtype=torch.bool, device=config.device)

            if self.shuffle:
                # Shuffle glimpse order on each batch
                seq_len = input.shape[1]
                perm = torch.randperm(seq_len, device=input.device)
                input = input[:, perm, :]
                shape_label = shape_label[:, perm, :] # need to  shuffle the shape label to match
                is_real = is_real[:, perm]

            # The real stopping point after any shuffle: the LAST (in whatever order the model
            # now sees) position that's a real glimpse, not padding -- by then all real evidence
            # has been seen regardless of where padding fell. A GRU doesn't freeze under a
            # repeated input (its hidden state keeps evolving), so reading out the final loop step
            # unconditionally is NOT equivalent to this (equals it only under --timesteps=fixed,
            # where every position is real and this is a no-op).
            real_idx = (is_real.long() * torch.arange(n_glimpses, device=config.device).unsqueeze(0)).amax(dim=1)
            map_at_real_idx = None

            input_dim = input.shape[0]
            self.model.zero_grad()
            hidden = self.model.initHidden(input_dim).to(config.device)
            last_pred_num   = None
            last_map_logits = None

            for t in range(n_glimpses):
                pred_num, pred_shape, map, hidden, _, _, _= self.model(input[:, t, :], hidden) # pred_num has shape (B, n_shapes, K+1) (logits).
                last_pred_num   = pred_num
                last_map_logits = map
                is_real_step = (real_idx == t).view(-1, *([1] * (map.dim() - 1)))
                map_at_real_idx = map.clone() if map_at_real_idx is None else torch.where(is_real_step, map, map_at_real_idx)
            last_map_logits = map_at_real_idx

            if counting or map_only:
                # --- MAP loss: BCE on per-shape maps [B,S,M] --- (shared by 'counting' and 'map' heads)
                (map_loss, map_f1, per_shape_loss, per_shape_map_acc, per_shape_map_strict_acc, per_shape_precision,
                per_shape_recall, per_shape_spec, present_loss, absent_loss) = (
                    self._presence_map_loss_and_f1(last_map_logits, locations) if self.map_head_type == "presence"
                    else self._map_loss_bce_ce_and_f1(last_map_logits, locations))

                if self.map_head_type == "presence":
                    # presence_logit (BCE-trained) and value_logits (CE-trained) are never on a
                    # comparable scale, so decide presence/value in the same two stages the loss
                    # does, rather than a single argmax across all channels (compute_map_metrics).
                    pred_shape_map = self._presence_pred_shape_map(last_map_logits)
                    batch_metrics = compute_map_metrics_from_pred_map(
                        pred_shape_map,
                        locations.detach().cpu().numpy(),
                        absence_class=0,
                    )
                else:
                    logits_for_metrics = self._map_logits_for_metrics(last_map_logits)
                    fn = "sigmoid" if self.map_mode == "bce" else "softmax"
                    batch_metrics = compute_map_metrics(
                        logits_for_metrics.cpu().numpy(),
                        locations.detach().cpu().numpy(),
                        linkfunction=fn,
                        absence_class=0,  # this pipeline encodes absence as class 0, not the last class (see loaders.py)
                    )

                overall_acc = batch_metrics["overall_accuracy"]
                presence_acc = batch_metrics["presence_accuracy"]
                absence_acc = batch_metrics["absence_accuracy"]
                shape_jaccard = batch_metrics["shape_presence_jaccard"]
                strict_acc = batch_metrics["strict_accuracy"]
                mean_per_shape_acc = batch_metrics["mean_per_shape_accuracy"]
                mean_per_location_acc = batch_metrics["mean_per_location_accuracy"]

                # --- NUM loss: CE on counts --- (only meaningful when a count readout exists;
                # the 'map' head has no downstream count readout, so there's nothing to compute
                # a count loss/accuracy from -- use an inert zero placeholder instead so the
                # shared bookkeeping below doesn't need its own map_only branch.)
                if counting:
                    if self.count_mode == 'total':  # total counts [B]
                        num_loss, acc, _ = self._totalcount_ce_loss_and_acc(last_pred_num, target.to(config.device).long())
                    elif self.count_mode == 'per_shape':  # per-shape counts [B,S]
                        (num_loss, per_sample_ce, per_class_loss,
                        per_class_acc, acc_ratio, pred_counts) = self._countvec_losses_and_metrics(last_pred_num, target.to(config.device).long())
                        acc = acc_ratio * 100.0
                else:  # map_only: no count readout to compute a count loss from
                    num_loss = torch.zeros((), device=config.device)
                    acc = float('nan')

                if self.use_loss == 'map':
                    loss = map_loss
                elif self.use_loss == 'num':
                    loss = num_loss
                else:                       # 'both' or anything else defaulting to both
                    loss = num_loss + map_loss                            
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()

                epoch_num_loss.append(num_loss.item())                               
                epoch_map_loss.append(map_loss.item())                               
                epoch_acc_list.append(acc)                                           
                map_f1_list.append(map_f1)  
                                                         
                percls_acc_accum.append(per_shape_map_acc)   
                percls_losses_accum.append(per_shape_loss)
                percls_strict_acc_accum.append(per_shape_map_strict_acc)
                percls_prec_accum.append(per_shape_precision)
                percls_recall_accum.append(per_shape_recall)
                percls_spec_accum.append(per_shape_spec)
                present_loss_accum.append(present_loss)
                absent_loss_accum.append(absent_loss)

                overall_acc_acum.append(overall_acc)
                presence_acc_accum.append(presence_acc)
                absence_acc_accum.append(absence_acc)
                shape_jaccard_accum.append(shape_jaccard)
                strict_acc_accum.append(strict_acc)
                mean_per_shape_acc_accum.append(mean_per_shape_acc)
                mean_per_location_acc_accum.append(mean_per_location_acc)

                # epoch_loss += loss.item()
                # percls_acc_sum  += per_class_loss.detach().cpu()
                # percls_loss_sum += per_class_loss.detach().cpu()
                # acc_sum += acc
                # n_batches += 1

            else:
                losses, pred = self.get_losses(pred_num, target.to(config.device), map, locations, ep, noreduce)
                loss, num_loss, map_loss, map_loss_to_add = losses

                if config.learn_shape:
                    shape_loss /= n_glimpses
                    loss += shape_loss
                    shape_epoch_loss += shape_loss.item()
                else:
                    shape_epoch_loss += -1

                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip_norm)
                self.optimizer.step()

                epoch_loss += loss.item()
                correct_num += pred.eq(target.view_as(pred)).sum().item()
                num_epoch_loss += num_loss.item()
                epoch_loss += loss.item()
                map_f1_sum += get_f1(map, locations, config.task_type)

                if self.config.save_batch_confusion:
                    conf_tr = self.calculate_confusion(target, pred)
                    conf_tr = np.divide(conf_tr, conf_tr.sum(axis=0), where=conf_tr.sum(axis=0)!=0 ) # normalise by number of instances of each class seen this minibatch
                    self.batch_confusion[ep-1, i] = conf_tr

        if counting or map_only:
            if self.scheduler is not None:
                self.scheduler.step()
            if self.use_loss == 'map':
                ep_loss = np.mean(epoch_map_loss)
            elif self.use_loss == 'num':
                ep_loss = np.mean(epoch_num_loss)
            else:
                ep_loss = (np.mean(epoch_num_loss) + np.mean(epoch_map_loss))
            #ep_loss     = (np.mean(epoch_num_loss) + np.mean(epoch_map_loss))         
            ep_num_loss = np.mean(epoch_num_loss)                                    
            ep_map_loss = np.mean(epoch_map_loss)                                    
            ep_acc      = np.mean(epoch_acc_list)                                     
            map_f1_mean = float(np.mean(map_f1_list)) if map_f1_list else 0.0         
       
            to_np = lambda x: (x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x))
            ep_percls_map_loss = np.stack([to_np(x) for x in percls_losses_accum], axis=0).mean(axis=0)
            ep_percls_map_acc  = np.stack([to_np(x) for x in percls_acc_accum], axis=0).mean(axis=0)
            ep_percls_map_strict = np.stack([to_np(x) for x in percls_strict_acc_accum], axis=0).mean(axis=0)
            ep_percls_map_prec = np.stack([to_np(x) for x in percls_prec_accum], axis=0).mean(axis=0)
            ep_percls_map_recall = np.stack([to_np(x) for x in percls_recall_accum], axis=0).mean(axis=0)
            ep_percls_map_spec = np.stack([to_np(x) for x in percls_spec_accum], axis=0).mean(axis=0)  

            ep_overall_acc = np.mean(overall_acc_acum)
            ep_presence_acc = np.mean(presence_acc_accum)
            ep_absence_acc = np.mean(absence_acc_accum)
            ep_shape_jaccard = np.mean(shape_jaccard_accum)
            ep_strict_acc = np.mean(strict_acc_accum)
            ep_mean_per_shape_acc = np.mean(mean_per_shape_acc_accum)
            ep_mean_per_location_acc = np.mean(mean_per_location_acc_accum)

            ep_present_loss = np.mean(present_loss_accum)
            ep_absent_loss  = np.mean(absent_loss_accum)


            return (ep_loss, ep_num_loss, ep_acc, None, ep_map_loss,
                    map_f1_mean, ep_percls_map_acc, ep_percls_map_loss,
                    ep_percls_map_strict, ep_percls_map_prec, ep_percls_map_recall,
                    ep_percls_map_spec, ep_present_loss, ep_absent_loss, ep_overall_acc,
                    ep_presence_acc, ep_absence_acc, ep_shape_jaccard, ep_strict_acc,
                    ep_mean_per_shape_acc, ep_mean_per_location_acc)

            # epoch_loss /= max(1, n_batches)
            # percls_acc  = (percls_acc_sum / max(1, n_batches)).numpy()
            # percls_loss = (percls_loss_sum / max(1, n_batches)).numpy()
            # acc = 100.0 * (acc_sum / max(1, n_batches))
            # map_epoch_loss = (-1, -1)
            # map_f1 = -1
            # return epoch_loss, float(num_loss_scalar.detach().cpu().item()), acc, -1, map_epoch_loss, map_f1, percls_acc, percls_loss

        else:
            if self.scheduler is not None:
                self.scheduler.step()
            accuracy = 100. * (correct_num / len(loader.dataset))
            epoch_loss /= len(loader)
            num_epoch_loss /= len(loader)
            map_f1 = 100. * (map_f1_sum / len(loader)) if (self.config.use_loss != 'num') else -1
            map_epoch_loss = (map_epoch_loss / len(loader), -1) if (self.config.use_loss != 'num') else (-1, -1)
            return epoch_loss, num_epoch_loss, accuracy, shape_epoch_loss, map_epoch_loss, map_f1

    
    # def train_old(self, loader, ep):
    #     self.model.train()
    #     noreduce = False
    #     config = self.config
    #     correct = 0
    #     f1_sum = 0
    #     epoch_loss = 0
    #     num_epoch_loss = 0
    #     # map_epoch_loss = 0
    #     count_map_epoch_loss = 0
    #     shape_epoch_loss = 0
    #     #task_type = getattr(self.config, 'task_type', 'count')

    #     for i, (_, input, target, num_dist, locations, shape_label, _, *extra) in enumerate(loader):
    #         # assert all(locations.sum(dim=1) == target)
    #         input = input.to(config.device)
    #         n_glimpses = input.shape[1]
    #         seq_len = input.shape[1]
    #         if self.shuffle:
    #             # Shuffle glimpse order on each batch
    #             # for i, row in enumerate(input):
    #                 # input[i, :, :] = row[torch.randperm(seq_len), :]
    #             perm = torch.randperm(seq_len)
    #             input = input[:, perm, :]
    #             shape_label = shape_label[:, perm, :] # need to  shuffle the shape label to match 
                
    #         input_dim = input.shape[0]

    #         self.model.zero_grad()
    #         hidden = self.model.initHidden(input_dim)
    #         hidden = hidden.to(config.device)

    #         for t in range(n_glimpses):
    #             pred_num, pred_shape, map, hidden, _, _ = self.model(input[:, t, :], hidden)
    #             shape_loss=0
    #             if config.learn_shape:
    #                 shape_loss_mse = criterion_mse(pred_shape, shape_label[:, t, :])
    #                 # shape_loss_ce = criterion(pred_shape, shape_label[:, t, :])
    #                 shape_loss += shape_loss_mse #+ shape_loss_ce
                    
    #                 # shape_loss.backward(retain_graph=True)

    #         losses, pred = self.get_losses(pred_num, target, map, locations, ep, noreduce)
    #         loss, num_loss, map_loss, map_loss_to_add = losses
           
    #         if config.learn_shape:
    #             shape_loss /= n_glimpses
    #             loss += shape_loss
    #             shape_epoch_loss += shape_loss.item()
    #         else:
    #             shape_epoch_loss += -1

    #         loss.backward()
    #         # Debugging code to monitor gradient norm at each layer
    #         # if i == len(loader) - 1:
    #         #     for name, layer in self.model.named_parameters():
    #         #         if layer.grad is not None:
    #         #             print(f'{name}:\t\t{layer.grad.norm().item():.4f}')
    #         #         else:
    #         #             print(f'{name}:\t\tgrad is None')
    #         nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip_norm)
    #         self.optimizer.step()

    #         correct += pred.eq(target.view_as(pred)).sum().item()
    #         f1_sum += get_f1(map, locations, config.task_type)
    #         epoch_loss += loss.item()
    #         num_epoch_loss += num_loss.item()
    #         # if not isinstance(map_loss_to_add, int):
    #             # map_loss_to_add = map_loss_to_add.item()
       
    #         count_map_epoch_loss += map_loss_to_add
    #         #count_map_epoch_loss += (map_loss_to_add.item() if isinstance(map_loss_to_add, torch.Tensor) else map_loss_to_add)

    #         # count_map_epoch_loss += count_map_loss_to_add
    #         if self.config.save_batch_confusion:
    #             conf_tr = self.calculate_confusion(target, pred)
    #             conf_tr = np.divide(conf_tr, conf_tr.sum(axis=0), where=conf_tr.sum(axis=0)!=0 ) # normalise by number of instances of each class seen this minibatch
    #             self.batch_confusion[ep-1, i] = conf_tr
            
    #     accuracy = 100. * (correct/len(loader.dataset))
    #     # map_acc = 100 * (correct_map/(len(loader)))
    #     map_f1 = 100. * (f1_sum/len(loader))
    #     self.current_map_f1 = map_f1
    #     epoch_loss /= len(loader)
    #     num_epoch_loss /= len(loader)
    #     if self.scheduler is not None:
    #         self.scheduler.step()
    #     # self.scheduler.step(epoch_loss)
    #     # self.scheduler.step(accuracy)
    #     # full_map_epoch_loss /= len(loader)
    #     count_map_epoch_loss /= len(loader)
    #     map_epoch_loss = (count_map_epoch_loss, -1)
    #     shape_epoch_loss /= len(loader) #* n_glimpses
    #     return epoch_loss, num_epoch_loss, accuracy, shape_epoch_loss, map_epoch_loss, map_f1

    def plot_performance(self, test_results, train_losses, train_acc, confs, ep, config):

        base_name = config.base_name
        test_results['accuracy'] = test_results['correct'].astype(int)*100
        # data = test_results[test_results['test shapes'] == str(test_shapes) and test_results['test lums'] == str(lums)]
        data = test_results
        # max_pass = max(data['pass count'].max(), 6)
        # data = data[data['pass count'] < max_pass]
        self.make_loss_plot(data, train_losses, ep, config)
        # sns.countplot(data=test_results[test_results['correct']==True], x='epoch', hue='pass count')
        # plt.savefig(f'figures/toy/test_correct_{base_name}.png', dpi=300)
        # plt.close()

        (train_acc_count, _, _) = train_acc
        # accuracy = data.groupby(['epoch', 'pass count']).mean()
        # accuracy = data.groupby(['epoch', 'test shapes', 'test lums', 'pass count']).mean(numeric_only=True)
        accuracy = data.groupby(['epoch', 'testset', 'viewing']).mean(numeric_only=True)

        plt.plot(train_acc_count[:ep], ':', color='green', label='training accuracy')
        # sns.lineplot(data=accuracy, x='epoch', hue='test shapes',
        #             style='test lums', y='accuracy', alpha=0.7)
        sns.lineplot(data=accuracy, x='epoch', hue='testset',
                    style='viewing', y='accuracy', alpha=0.7)
        plt.legend()
        plt.grid()
        title = f'{config.model_type} trainon-{config.train_on} train_shapes-{config.train_shapes}'
        plt.title(title)
        plt.ylim([0, 102])
        plt.ylabel('Accuracy on number task')
        plt.savefig(f'{config.fig_dir}/accuracy_{base_name}.png', dpi=300)
        plt.close()

        # by integration score plot
        # accuracy = accuracy[]
        # plt.plot(train_acc_count[:ep + 1], ':', color='green', label='training accuracy')
        # sns.lineplot(data=accuracy, x='epoch', hue='pass count',
        #              y='accuracy', alpha=0.7)
        # plt.legend()
        # plt.grid()
        # plt.title(title)
        # plt.ylim([0, 102])
        # plt.ylabel('Accuracy on number task')
        # plt.savefig(f'figures/toy/letters/accuracy_byintegration_{base_name}.png', dpi=300)
        # plt.close()

        # acc_on_difficult = accuracy.loc[ep, 5.0]['accuracy']
        # print(f'Testset {ts}, Accuracy on level 5 difficulty: {acc_on_difficult}')
        if self.config.use_loss != 'map':
            self.plot_confusion(confs)
            
    def plot_performance_quick(self, test_losses, test_accs, train_losses, train_acc, confs, ep, config):
        if config.human_sim:
            labels = ['valid free', 'valid fixed', 'ood free', 'ood fixed']
        else:
            labels = ['validation', 'ood_shape', 'ood_lum', 'ood_both']
        plt.style.use('tableau-colorblind10')
        base_name = config.base_name
        # test_results['accuracy'] = test_results['correct'].astype(int)*100
        # # data = test_results[test_results['test shapes'] == str(test_shapes) and test_results['test lums'] == str(lums)]
        # data = test_results
        # max_pass = max(data['pass count'].max(), 6)
        # data = data[data['pass count'] < max_pass]
        self.make_loss_plot_quick(test_losses, train_losses, ep, config)
        # sns.countplot(data=test_results[test_results['correct']==True], x='epoch', hue='pass count')
        # plt.savefig(f'figures/toy/test_correct_{base_name}.png', dpi=300)
        # plt.close()
        (train_acc_count, _, _, train_map_acc) = train_acc
        (te_acc_count, te_acc_map) = test_accs
        # accuracy = data.groupby(['epoch', 'pass count']).mean()
        # accuracy = data.groupby(['epoch', 'test shapes', 'test lums', 'pass count']).mean(numeric_only=True)
        # accuracy = data.groupby(['epoch', 'testset', 'viewing']).mean(numeric_only=True)
        fig, (ax1, ax2) = plt.subplots(1,2)
        ax1.plot(train_acc_count[:ep], ':', color='green', label='training accuracy')
        # sns.lineplot(data=accuracy, x='epoch', hue='test shapes',
        #             style='test lums', y='accuracy', alpha=0.7)
        # sns.lineplot(data=accuracy, x='epoch', hue='testset',
        #             style='viewing', y='accuracy', alpha=0.7)
        ax1.plot(te_acc_count[0][:ep], label=labels[0])
        ax1.plot(te_acc_count[1][:ep], label=labels[1])
        ax1.plot(te_acc_count[2][:ep], label=labels[2])
        ax1.plot(te_acc_count[3][:ep], label=labels[3])
        ax1.set_title('Number Accuracy')
        ax1.legend()
        ax1.grid()
        # title = f'{config.model_type} trainon-{config.train_on} train_shapes-{config.train_shapes}'
        # plt.title(title)
        ax1.set_ylim([0, 102])
        # ax1.set_ylabel('Accuracy on number task')
        
        ax2.plot(train_map_acc[1:ep], ':', color='green', label='training accuracy')
        ax2.plot(te_acc_map[0][:ep], label=labels[0])
        ax2.plot(te_acc_map[1][:ep], label=labels[1])
        ax2.plot(te_acc_map[2][:ep], label=labels[2])
        ax2.plot(te_acc_map[3][:ep], label=labels[2])
        ax2.set_ylim([0, 102])
        ax2.grid()
        ax2.set_title('Map F1')
        # ax2.set_ylabel('Accuracy on map task')
        plt.tight_layout()
        plt.savefig(f'{config.fig_dir}/accuracy_{base_name}.png', dpi=300)
        plt.close()

        # by integration score plot
        # accuracy = accuracy[]
        # plt.plot(train_acc_count[:ep + 1], ':', color='green', label='training accuracy')
        # sns.lineplot(data=accuracy, x='epoch', hue='pass count',
        #              y='accuracy', alpha=0.7)
        # plt.legend()
        # plt.grid()
        # plt.title(title)
        # plt.ylim([0, 102])
        # plt.ylabel('Accuracy on number task')
        # plt.savefig(f'figures/toy/letters/accuracy_byintegration_{base_name}.png', dpi=300)
        # plt.close()

        # acc_on_difficult = accuracy.loc[ep, 5.0]['accuracy']
        # print(f'Testset {ts}, Accuracy on level 5 difficulty: {acc_on_difficult}')
        if self.config.use_loss != 'map':
            self.plot_confusion(confs)

    def update_confusion(self, target, pred, num_dist, confusion_matrix):
        if confusion_matrix is None:
            if 'unique' in self.config.challenge:
                max_num = 3
                min_num = 1
                confusion_matrix = np.zeros((max_num, max_num))
            else:
                # confusion_matrix = np.zeros((self.nclasses-self.config.min_num, self.nclasses-self.config.min_num))
                confusion_matrix = np.zeros((self.nclasses, self.nclasses))
            
        for label, prediction in zip(target, pred):
            # confusion_matrix[label - self.to_subtract, prediction - self.to_subtract] += 1
            confusion_matrix[label, prediction] += 1
        return confusion_matrix
    
    def calculate_confusion(self, target, pred):
        confusion_matrix = np.zeros((self.nclasses, self.nclasses))
        for label, prediction in zip(target, pred):
            # confusion_matrix[label - self.to_subtract, prediction - self.to_subtract] += 1
            confusion_matrix[label, prediction] += 1
        return confusion_matrix

    def plot_confusion(self, confs):
        
        fig, axs = plt.subplots(2, 2, figsize=(19, 16))
        maxes = [mat.max() for mat in confs]
        vmax = max(maxes)
        axs = axs.flatten()
        shape_lum = product(self.config.test_shapes, self.config.lum_sets)
            # for i, (shape, lum) in enumerate(shape_lum):
        for i, (ax, (shape, lum)) in enumerate(zip(axs, shape_lum)):
            ax.matshow(confs[i], cmap='Greys', vmin=0, vmax=vmax)
            ax.set_aspect('equal', adjustable='box')
            ax.set_title(f'shapes={shape} lums={lum}')
            ax.set_xticks(self.ticks, self.ticklabels)
            ax.set_xlabel('Predicted Class')
            ax.set_ylabel('True Class')
            ax.set_yticks(self.ticks, self.ticklabels)
            # ax2 = ax.twinx()
            # ax2.set_yticks(ticks, np.sum(confs[i], axis=1))
        fig.tight_layout()
        plt.savefig(f'{self.config.fig_dir}/confusion_{self.config.base_name}.png', dpi=300)
        plt.close()

    def make_loss_plot(self, data, train_losses, ep, config):
        # train_num_loss, train_full_map_loss, _, train_sh_loss = train_losses
        (train_num_losses, train_map_losses, train_sh_loss) = train_losses
        (train_num_loss, _, _) = train_num_losses
        (train_count_map_loss, _, _) = train_map_losses
        ## PLOT LOSS FOR BOTH OBJECTIVES
        fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=[9,9], sharex=True)
        # sns.lineplot(data=data, x='epoch', y='num loss', hue='pass count', ax=ax1)
        ax1.plot(train_num_loss[:ep], ':', color='green', label='training loss')
        # sns.lineplot(data=data, x='epoch', y='num loss', hue='test shapes',
        #             style='test lums', ax=ax1, legend=False, alpha=0.7)
        sns.lineplot(data=data, x='epoch', y='num loss', hue='testset',
                    style='viewing', ax=ax1, legend=False, alpha=0.7)

        # ax1.legend(title='Integration Difficulty')
        ax1.set_ylabel('Number Loss')
        mt = config.model_type #+ '-nosymbol' if nonsymbolic else config.model_type
        # title = f'{mt} trainon-{config.train_on} train_shapes-{config.train_shapes} \n test_shapes-{test_shapes} useloss-{config.use_loss} lums-{lums}'
        title = f'{mt} trainon-{config.train_on} train_shapes-{config.train_shapes}'
        ax1.set_title(title)
        ylim = ax1.get_ylim()
        ax1.set_ylim([-0.05, ylim[1]])
        ax1.grid()
        # plt.savefig(f'figures/toy/test_num-loss_{base_name_test}.png', dpi=300)
        # plt.close()

        # sns.lineplot(data=data, x='epoch', y='map loss', hue='pass count', ax=ax2, estimator='mean')
        ax2.plot(train_count_map_loss[:ep], ':', color='green', label='training loss')
        # sns.lineplot(data=data, x='epoch', y='full map loss', hue='test shapes',
        #             style='test lums', ax=ax2, estimator='mean', legend=False, alpha=0.7)
        sns.lineplot(data=data, x='epoch', y='full map loss', hue='testset',
                    style='viewing', ax=ax2, estimator='mean', legend=False, alpha=0.7)
        ax2.set_ylabel('Count Map Loss')
        # plt.title(title)
        ylim = ax2.get_ylim()
        ax2.set_ylim([-0.05, ylim[1]])
        ax2.grid()

        ax3.plot(train_sh_loss[:ep], ':', color='green', label='training loss')
        if 'shape loss' in data.columns:
            # sns.lineplot(data=data, x='epoch', y='shape loss', hue='test shapes',
            #             style='test lums', ax=ax3, estimator='mean', alpha=0.7)
            sns.lineplot(data=data, x='epoch', y='shape loss', hue='testset',
                        style='viewing', ax=ax3, estimator='mean', alpha=0.7)
        ax3.set_ylabel('Shape Loss')
        # plt.title(title)
        ylim = ax3.get_ylim()
        ax3.set_ylim([-0.05, ylim[1]])
        ax3.grid()
        fig.tight_layout()
        # ax2.legend(title='Integration Difficulty')
        ax3.legend()
        plt.savefig(f'{config.fig_dir}/loss_{config.base_name}.png', dpi=300)
        plt.close()
        
    def make_loss_plot_quick(self, test_losses, train_losses, ep, config):
        plt.style.use('tableau-colorblind10')
        if config.human_sim:
            labels = ['valid free', 'valid fixed', 'ood free', 'ood fixed']
        else:
            labels = ['validation', 'ood_shape', 'ood_lum', 'ood_both']
        (test_loss, test_count_num_loss, test_count_map_loss, test_sh_loss) = test_losses
        (train_num_losses, train_map_losses, train_sh_loss) = train_losses
        (train_num_loss, _, _) = train_num_losses
        (train_count_map_loss, _, _) = train_map_losses
                ## PLOT LOSS FOR BOTH OBJECTIVES
        fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=[9,9], sharex=True)
        # sns.lineplot(data=data, x='epoch', y='num loss', hue='pass count', ax=ax1)
        ax1.plot(test_count_num_loss[0][:ep], label=f'{labels[0]} loss', alpha=0.7)
        ax1.plot(test_count_num_loss[1][:ep], label=f'{labels[1]} loss', alpha=0.7)
        ax1.plot(test_count_num_loss[2][:ep], label=f'{labels[2]} loss', alpha=0.7)
        ax1.plot(test_count_num_loss[3][:ep], label=f'{labels[3]} loss', alpha=0.7)
        ax1.plot(train_num_loss[:ep], ':', color='green', label='training loss')
        ax1.set_ylabel('Number Loss')
        mt = config.model_type #+ '-nosymbol' if nonsymbolic else config.model_type
        # title = f'{mt} trainon-{config.train_on} train_shapes-{config.train_shapes} \n test_shapes-{test_shapes} useloss-{config.use_loss} lums-{lums}'
        title = f'{mt} trainon-{config.train_on} train_shapes-{config.train_shapes}'
        ax1.set_title(title)
        ylim = ax1.get_ylim()
        ax1.set_ylim([-0.05, ylim[1]])
        ax1.grid()
        ax1.legend()
        # plt.savefig(f'figures/toy/test_num-loss_{base_name_test}.png', dpi=300)
        # plt.close()

        # sns.lineplot(data=data, x='epoch', y='map loss', hue='pass count', ax=ax2, estimator='mean')
        ax2.plot(test_count_map_loss[0][:ep], label=f'{labels[0]} loss', alpha=0.7)
        ax2.plot(test_count_map_loss[1][:ep], label=f'{labels[1]} loss', alpha=0.7)
        ax2.plot(test_count_map_loss[2][:ep], label=f'{labels[2]} loss', alpha=0.7)
        ax2.plot(test_count_map_loss[3][:ep], label=f'{labels[3]} loss', alpha=0.7)
        ax2.plot(train_count_map_loss[:ep], ':', color='green', label='training loss')
        ax2.legend()
        ax2.set_ylabel('Count Map Loss')
        # plt.title(title)
        ylim = ax2.get_ylim()
        ax2.set_ylim([-0.05, ylim[1]])
        ax2.grid()
        
        ax3.plot(test_sh_loss[0][:ep], label=f'{labels[0]} loss', alpha=0.7)
        ax3.plot(test_sh_loss[1][:ep], label=f'{labels[1]} loss', alpha=0.7)
        ax3.plot(test_sh_loss[2][:ep], label=f'{labels[2]} loss', alpha=0.7)
        ax3.plot(test_sh_loss[3][:ep], label=f'{labels[3]} loss', alpha=0.7)
        ax3.plot(train_sh_loss[:ep], ':', color='green', label='training loss')
        ax3.legend()
        ax3.set_ylabel('Shape Loss')
        # plt.title(title)
        ylim = ax3.get_ylim()
        ax3.set_ylim([-0.05, ylim[1]])
        ax3.grid()
        
        
        plt.savefig(f'{config.fig_dir}/loss_{config.base_name}.png', dpi=300)
        plt.close()
        
    @torch.no_grad()
    def save_activations(self, model, test_loaders, basename, config):
        """
        Pass data through model and save activations at various points in the architecture.

        Include other trial details: number of targets, number of distractors, model prediction
        (softmax outputs), xy coordinates (in pixels).

        Args:
            model (torch nn.Module): The torch model whose activations should be calculated and saved
            test_loaders (list): torch DataLoaders for each of the test datasets
            basename (str): base file name indicating relevant model, data, and training parameters
            config (Namespace): configuration variables for these model run
        """
        model.eval()
        device = self.config.device
        softmax = nn.Softmax(dim=1)
        shape_lum = [(getattr(loader, 'pair_group', None), getattr(loader, 'lums', None))
             for loader in test_loaders]
        #shape_lum = product(config.test_shapes, config.lum_sets)
        n_glimpses = config.n_glimpses
        if config.human_sim:
            test_names = ['val_free', 'val_fixed', 'ood_free', 'ood_fixed']
        else:
            test_names = ['validation', 'new-luminances', 'new-shapes', 'new_both']
       
        #sets_to_save = [3]
        sets_to_save = range(len(test_loaders))
        # 
        for ts, (test_loader, (test_shapes, lums)) in enumerate(zip(test_loaders, shape_lum)):
        # only save new-both test set for now
        # ts = 3
        # test_loader = test_loaders[-1]
            if ts not in sets_to_save:
                continue
            # Initialize
            start = 0
            test_size = len(test_loader.dataset)
            
            hidden_act = np.zeros((test_size, n_glimpses, config.h_size))
            # premap_act = np.zeros((test_size, n_glimpses, config.h_size))
            # penult_act = np.zeros((test_size, n_glimpses, config.grid**2))
            glimpse_coords = np.zeros((test_size, n_glimpses, 2))
            numerosity = np.zeros((test_size,))
            dist_num = np.zeros((test_size,))
            predicted_num = np.zeros((test_size, model.output_size))
            correct = np.zeros((test_size,))
            index = np.zeros((test_size,))

            object_coords = np.zeros((test_size, n_glimpses, 2))
            shape_map_  = np.zeros((test_size, 36))
            locations_min = np.zeros((test_size, 36))
            locations_max = np.zeros((test_size, 36))
            numerosity_min = np.zeros((test_size,))
            numerosity_max = np.zeros((test_size,))
            # Loop through minibatches
            # for i, (ind, input_, target, num_dist, all_loc, shape_label, pass_count) in enumerate(test_loader):
            for _, batch in enumerate(test_loader):
                (ind, input_, target, num_dist, all_loc, shape_label, pass_count, obj_coords, shape_map, loc_min, loc_max, num_min, num_max) = batch   
                
                input_ = input_.to(device)
                batch_size = input_.shape[0]
                index[start: start + batch_size] = ind.numpy()
                numerosity[start: start + batch_size] = target.cpu().detach().numpy()
                dist_num[start: start + batch_size] = num_dist.cpu().detach().numpy()

                object_coords[start:start + batch_size] = obj_coords.detach().cpu().numpy()
                shape_map_[start:start + batch_size] = shape_map.detach().cpu().numpy()
                locations_min[start:start + batch_size] = loc_min.detach().cpu().numpy()
                locations_max[start:start + batch_size] = loc_max.detach().cpu().numpy()
                numerosity_min[start:start + batch_size] = num_min.detach().cpu().numpy()
                numerosity_max[start:start + batch_size] = num_max.detach().cpu().numpy()

                hidden = model.initHidden(batch_size).to(device)
                xy = input_[:, :, :2].cpu().detach().numpy()
                glimpse_coords[start: start + batch_size] = xy
                for t in range(n_glimpses):
                    pred_num, _, _, hidden, premap, penult = model(input_[:, t, :], hidden)
                    hidden_act[start: start + batch_size, t] = hidden.cpu().detach().numpy()
                    # premap_act[start: start + batch_size, t] = premap.cpu().detach().numpy()
                    # penult_act[start: start + batch_size, t] = penult.cpu().detach().numpy()

                pred = pred_num.argmax(dim=1, keepdim=True)
                predicted_num[start: start + batch_size] = softmax(pred_num).cpu().detach().numpy()
                correct[start: start + batch_size] = pred.eq(target.view_as(pred)).cpu().detach().numpy().squeeze()
                
                start += batch_size
            # Retrieve image metadata in order for this epoch
            image_data = self.image_metadata[ts]
            # Can't save None to .mat so replace with empty array
            target_locations = np.array([np.array([]) if tl is None else tl for tl in image_data.target_coords_scaled[index].values], dtype=object)
            distractor_locations = np.array([np.array([]) if dl is None else dl for dl in image_data.distract_coords_scaled[index].values], dtype=object)
            # Save to file
            # cwd = os.getcwd()
            # print(cwd)
            # print(f'activations/{basename}_test-{test_names[ts]}')
            os.makedirs('activations', exist_ok=True)
            savename = f'activations/{basename}_test-{test_names[ts]}'


            # Put into pandas dataframe
            # image_data.loc(index)
            # variables = [index, numerosity, dist_num, hidden_act, predicted_num, correct, glimpse_coords]
            # columns=['index', 'numerosity', 'num_distractor', 'act_hidden', 'predicted_num', 'correct', 'glimpse_xy']
            # df = pd.DataFrame(columns=columns)
            # for var, col in zip(variables, columns): df[col] = var
            # df = df.join(image_data)
            
            # Compressed numpy
            np.savez(savename, numerosity=numerosity, 
                    act_hidden=hidden_act, 
                    # act_premap=premap_act, act_penult=penult_act, 
                    predicted_num=predicted_num, correct=correct,
                    glimpse_xy=glimpse_coords, 
                    object_coords=object_coords,
                    shape_map_=shape_map_,
                    locations_min=locations_min,
                    locations_max=locations_max,
                    numerosity_min=numerosity_min,
                    numerosity_max=numerosity_max)
            to_save = {'numerosity':numerosity, 'num_distractor':dist_num, 
                        'act_hidden':hidden_act, 
                        # 'act_premap':premap_act, 'act_penult':penult_act, 
                        'predicted_num':predicted_num, 'correct':correct,
                        'glimpse_xy':glimpse_coords, 
                        'target_locations': target_locations,
                        'distractor_locations': distractor_locations}
            # MATLAB
            # savemat(savename + '.mat', to_save)

    def get_map_loss(self, map, locations, noreduce=False):

        # print("Map logits shape:", map.shape)
        # print("Map labels unique:", torch.unique(locations))
        # print("Sample labels:", locations[0])
        # print("Map logits sample:", map[0])
        

        if noreduce:
            all_map_loss = self.criterion_bce_full_noreduce(map, locations)
            map_loss = all_map_loss.mean(axis=1)
            map_loss_to_add = map_loss.sum().item()
        else:
            map_loss = self.criterion_bce_full(map, locations)
            map_loss_to_add = map_loss.item()
        return map_loss, map_loss_to_add
    
    def get_losses(self, pred_num, target, map, locations, ep, noreduce):
        # Calculate number classification loss
        if noreduce:
            num_loss = criterion_noreduce(pred_num, target)
            pred = pred_num.argmax(dim=1, keepdim=True)
        else:
            num_loss = criterion(pred_num, target)
            pred = pred_num.argmax(dim=1, keepdim=True)
        
        # Calculate other losses and assign which to be optimized
        if self.config.use_loss == 'num':
            loss = num_loss
            map_loss_to_add = -1
            map_loss = None
        elif self.config.use_loss == 'map':
            map_loss, map_loss_to_add = self.get_map_loss(map, locations, noreduce)
            loss = map_loss
        elif self.config.use_loss == 'both':
            map_loss, map_loss_to_add = self.get_map_loss(map, locations, noreduce)
            loss = num_loss + map_loss
        elif self.config.use_loss == 'map_then_both':
            map_loss, map_loss_to_add = self.get_map_loss(map, locations, noreduce)
            if ep < 100:
            # if self.current_map_f1 < 99:
                loss = map_loss
            else:
                loss = num_loss + map_loss
        
        losses = (loss, num_loss, map_loss, map_loss_to_add)
        return losses, pred


class TrainerDistract(Trainer):
    def __init__(self, model, loaders, config):
        super().__init__(model, loaders, config)
        self.batch_confusion = np.zeros((config.n_epochs, len(loaders[0]), 3, self.nclasses, self.nclasses))
    
    def update_confusion(self, target, pred, num_dist, confusion_matrix):
        if confusion_matrix is None:
            # confusion_matrix = np.zeros((3, self.nclasses-self.config.min_num, self.nclasses-self.config.min_num))
            confusion_matrix = np.zeros((3, self.nclasses, self.nclasses))
        
        # for dist in [0, 1, 2]:
        for i, dist in enumerate(torch.unique(num_dist)):
            ind = num_dist == dist
            target_subset = target[ind]
            pred_subset = pred[ind]
            for j in range(target_subset.shape[0]):
                label = target_subset[j]
                # confusion_matrix[i, label-self.config.min_num, pred_subset[j]-self.config.min_num] += 1
                confusion_matrix[i, label, pred_subset[j]] += 1
        return confusion_matrix

    def plot_confusion(self, confs):
        distractor_set = [1, 2, 3]
        fig, axs = plt.subplots(len(distractor_set), 4, figsize=(19, 16))
        
        maxes = [mat.max() for mat in confs]
        vmax = max(maxes)
        # axs = axs.flatten()
        
        for j, dist in enumerate(distractor_set):
            shape_lum = product(self.config.test_shapes, self.config.lum_sets)
            for i, (shape, lum) in enumerate(shape_lum):
        # for i, (ax, (shape, lum)) in enumerate(zip(axs, shape_lum)):
                axs[j, i].matshow(confs[i][j, :, :], cmap='Greys', vmin=0, vmax=vmax)
                axs[j, i].set_aspect('equal', adjustable='box')
                axs[j, i].set_title(f'dist={dist} shapes={shape} lums={lum}')
                axs[j, i].set_xticks(self.ticks, self.ticklabels)
                axs[j, i].set_xlabel('Predicted Class')
                axs[j, i].set_ylabel('True Class')
                axs[j, i].set_yticks(self.ticks, self.ticklabels)
            # ax2 = ax.twinx()
            # ax2.set_yticks(ticks, np.sum(confs[i], axis=1))
        fig.tight_layout()
        plt.savefig(f'{self.config.fig_dir}/confusion_{self.config.base_name}.png', dpi=300)
        plt.close()


class FeedForwardTrainer(Trainer):
    def __init__(self, model, loaders, config):
        super().__init__(model, loaders, config)
    
    @torch.no_grad()
    def test(self, loader, ep):
        self.model.eval()
        noreduce = True
        config = self.config
        n_correct = 0
        correct_map = 0
        epoch_loss = 0
        num_epoch_loss = 0
        count_map_epoch_loss = 0
        confusion_matrix = None
        test_results = pd.DataFrame()
        # for i, (input, target, locations, shape_label, pass_count) in enumerate(loader):
        for i, (_, input, target, num_dist, all_loc, pass_count) in enumerate(loader):
            input = input.to(config.device)
            batch_results = pd.DataFrame()
            pred_num, map, _ = self.model(input)

            losses, pred = self.get_losses(pred_num, target, map, all_loc, ep, noreduce)
            loss, num_loss, map_loss, map_loss_to_add = losses
            correct = pred.eq(target.view_as(pred))
            
            batch_results['pass count'] = pass_count.detach().cpu().numpy()
            batch_results['correct'] = correct.cpu().numpy()
            batch_results['predicted'] = pred.detach().cpu().numpy()
            batch_results['true'] = target.detach().cpu().numpy()
            batch_results['loss'] = loss.detach().cpu().numpy()
            try:
                # Somehow before it was like just the first column was going
                # into batch_results, so just map loss for the first out of
                # nine location, instead of the average over all locations.
                # batch_results['map loss'] = map_loss.mean(axis=1).detach().cpu().numpy()
                # batch_results['map loss'] = map_loss.mean(axis=1).detach().cpu().numpy()
                batch_results['full map loss'] = map_loss.detach().cpu().numpy()
                # batch_results['count map loss'] = count_map_loss.detach().cpu().numpy()
            except:
                # batch_results['map loss'] = np.ones(loss.shape) * -1
                batch_results['full map loss'] = np.ones(loss.shape) * -1
                batch_results['count map loss'] = np.ones(loss.shape) * -1
            batch_results['num loss'] = num_loss.detach().cpu().numpy()
            # batch_results['shape loss'] = shape_loss.detach().cpu().numpy() if self.config.learn_shape else -1
            batch_results['epoch'] = ep
            test_results = pd.concat((test_results, batch_results))

            n_correct += correct.sum().item()
            # correct_map += (torch.round(torch.sigmoid(map)).eq(all_loc)*1.0).mean().item()
            correct_map += get_f1(map, all_loc, self.task_type)
            epoch_loss += loss.mean().item()
            num_epoch_loss += num_loss.mean().item()
            count_map_epoch_loss += map_loss_to_add
            # class-specific analysis and confusion matrix
            if self.config.use_loss != 'map':
                confusion_matrix = self.update_confusion(target, pred, num_dist, confusion_matrix)

        # These two lines should be the same
        # map_epoch_loss / len(loader.dataset)
        # test_results['map loss'].mean()

        accuracy = 100. * (n_correct/len(loader.dataset))
        map_acc = 100 * (correct_map/(len(loader)))
        epoch_loss /= len(loader)
        num_epoch_loss /= len(loader)
        # map_epoch_loss /= len(loader)
        if config.use_loss == 'num':
            # map_epoch_loss /= len(loader)
            count_map_epoch_loss /= len(loader)
        else:
            count_map_epoch_loss /= len(loader.dataset)
        map_epoch_loss = (count_map_epoch_loss, -1)
        shape_epoch_loss = -1
        return (epoch_loss, num_epoch_loss, accuracy, shape_epoch_loss,
                map_epoch_loss, test_results, confusion_matrix, map_acc)
    
    def train(self, loader, ep):
        self.model.train()
        noreduce = False
        correct = 0
        correct_map = 0
        epoch_loss = 0
        num_epoch_loss = 0
        # map_epoch_loss = 0
        count_map_epoch_loss = 0
        shape_epoch_loss = 0
        for i, (_, input, target, _, locations, _) in enumerate(loader):
            input = input.to(self.config.device)
            # assert all(locations.sum(dim=1) == target)
            self.model.zero_grad()
            pred_num, map, _ = self.model(input)
            losses, pred = self.get_losses(pred_num, target, map, locations, ep, noreduce)
            loss, num_loss, _, map_loss_to_add = losses
            loss.backward()

            self.optimizer.step()

            correct += pred.eq(target.view_as(pred)).sum().item()
            # correct_map += (torch.round(torch.sigmoid(map)).eq(locations)*1.0).mean().item()
            correct_map += get_f1(map, locations, self.task_type)
            epoch_loss += loss.item()
            num_epoch_loss += num_loss.item()
            # if not isinstance(map_loss_to_add, int):
                # map_loss_to_add = map_loss_to_add.item()
            count_map_epoch_loss += map_loss_to_add
            # count_map_epoch_loss += count_map_loss_to_add
            if self.config.save_batch_confusion:
                conf_tr = self.calculate_confusion(target, pred)
                conf_tr = np.divide(conf_tr, conf_tr.sum(axis=0), where=conf_tr.sum(axis=0)!=0 ) # normalise by number of instances of each class seen this minibatch
                self.batch_confusion[ep-1, i] = conf_tr
        
        accuracy = 100. * (correct/len(loader.dataset)) # scale by number of images
        map_acc = 100 * (correct_map/(len(loader))) # scale by number of minibatches
        epoch_loss /= i+1
        if self.scheduler is not None:
            self.scheduler.step() # for scheduler that is not metric dependent
        # self.scheduler.step(epoch_loss)
        # self.scheduler.step(accuracy)
        num_epoch_loss /= i+1
        # full_map_epoch_loss /= len(loader)
        count_map_epoch_loss /= i+1
        map_epoch_loss = (count_map_epoch_loss, -1)
        shape_epoch_loss = -1
        return epoch_loss, num_epoch_loss, accuracy, shape_epoch_loss, map_epoch_loss, map_acc

    @torch.no_grad()
    def save_activations(self, model, test_loaders, basename, config):
        """
        Pass data through model and save activations at various points in the architecture.

        Include other trial details: number of targets, number of distractors, model prediction
        (softmax outputs), xy coordinates (in pixels).

        Args:
            model (torch nn.Module): The torch model whose activations should be calculated and saved
            test_loaders (list): torch DataLoaders for each of the test datasets
            basename (str): base file name indicating relevant model, data, and training parameters
            config (Namespace): configuration variables for these model run
        """
        model.eval()
        device = self.config.device
        softmax = nn.Softmax(dim=1)
        shape_lum = product(config.test_shapes, config.lum_sets)
        n_glimpses = config.n_glimpses
        test_names = ['validation', 'new-luminances', 'new-shapes', 'new_both']
        # test_names = ['val_free', 'val_fixed', 'ood_free', 'ood_fixed']
        sets_to_save = [0, 3] # also save acts of validation set if baseline model
        # 
        for ts, (test_loader, (test_shapes, lums)) in enumerate(zip(test_loaders, shape_lum)):
        # only save new-both test set for now
        # ts = 3
        # test_loader = test_loaders[-1]
            if ts not in sets_to_save:
                continue
            # Initialize
            start = 0
            test_size = len(test_loader.dataset)
            
            premap_act = np.zeros((test_size, model.fc1_size))

            glimpse_coords = np.zeros((test_size, n_glimpses, 2))
            numerosity = np.zeros((test_size,))
            dist_num = np.zeros((test_size,))
            predicted_num = np.zeros((test_size, model.output_size))
            correct = np.zeros((test_size,))
            index = np.zeros((test_size,))
            # Loop through minibatches
            for i, (ind, input_, target, num_dist, all_loc, pass_count) in enumerate(test_loader):
                input_ = input_.to(device)
                batch_size = input_.shape[0]
                index[start: start + batch_size] = ind.numpy()
                numerosity[start: start + batch_size] = target.cpu().detach().numpy()
                dist_num[start: start + batch_size] = num_dist.cpu().detach().numpy()

                pred_num, _, premap  = model(input_)
                premap_act[start: start + batch_size] = premap.cpu().detach().numpy()


                pred = pred_num.argmax(dim=1, keepdim=True)
                predicted_num[start: start + batch_size] = softmax(pred_num).cpu().detach().numpy()
                correct[start: start + batch_size] = pred.eq(target.view_as(pred)).cpu().detach().numpy().squeeze()
                
                start += batch_size
            # Retrieve image metadata in order for this epoch
            image_data = self.image_metadata[ts]
            # Can't save None to .mat so replace with empty array
            target_locations = np.array([np.array([]) if tl is None else tl for tl in image_data.target_coords_scaled[index].values], dtype=object)
            distractor_locations = np.array([np.array([]) if dl is None else dl for dl in image_data.distract_coords_scaled[index].values], dtype=object)
            # Save to file
            os.makedirs("activations", exist_ok=True)
            savename = f'activations/{basename}_test-{test_names[ts]}'
            # Compressed numpy
            np.savez(savename, numerosity=numerosity, num_distractor=dist_num, 
                    act_premap=premap_act, 
                    predicted_num=predicted_num, correct=correct, 
                    target_locations=target_locations,
                    distractor_locations=distractor_locations)
            to_save = {'numerosity':numerosity, 'num_distractor':dist_num, 
                    'act_premap':premap_act, 
                    'predicted_num':predicted_num, 'correct':correct, 
                    'target_locations': target_locations,
                    'distractor_locations': distractor_locations}

            # MATLAB
            savemat(savename + '.mat', to_save)
    
class FeedForwardTrainerDistract(FeedForwardTrainer, TrainerDistract):
    def __init__(self, model, loaders, config):
        super().__init__(model, loaders, config)
    
    
class RecurrentTrainer(Trainer):
    """For nonglimpsing recurrent models that process the whole image."""
    def __init__(self, model, loaders, config):
        super().__init__(model, loaders, config)
    
    @torch.no_grad()
    def test(self, loader, ep):
        self.model.eval()
        noreduce = True
        config = self.config
        n_correct = 0
        correct_map = 0
        epoch_loss = 0
        num_epoch_loss = 0
        count_map_epoch_loss = 0
        confusion_matrix = None
        test_results = pd.DataFrame()
        # for i, (input, target, locations, shape_label, pass_count) in enumerate(loader):
        for i, (_, input, target, num_dist, all_loc, pass_count) in enumerate(loader):
            input = input.to(config.device)
            input_dim = input.shape[0]
            n_glimpses = config.n_glimpses
            batch_results = pd.DataFrame()
            hidden = self.model.initHidden(input_dim)
            hidden = hidden.to(self.config.device)

            for t in range(n_glimpses):
                pred_num, _, map, hidden, _, _ = self.model(input, hidden)
            # pred_num, map, _ = self.model(input)

            losses, pred = self.get_losses(pred_num, target, map, all_loc, ep, noreduce)
            loss, num_loss, map_loss, map_loss_to_add = losses
            correct = pred.eq(target.view_as(pred))
            
            batch_results['pass count'] = pass_count.detach().cpu().numpy()
            batch_results['correct'] = correct.cpu().numpy()
            batch_results['predicted'] = pred.detach().cpu().numpy()
            batch_results['true'] = target.detach().cpu().numpy()
            batch_results['loss'] = loss.detach().cpu().numpy()
            try:
                # Somehow before it was like just the first column was going
                # into batch_results, so just map loss for the first out of
                # nine location, instead of the average over all locations.
                # batch_results['map loss'] = map_loss.mean(axis=1).detach().cpu().numpy()
                # batch_results['map loss'] = map_loss.mean(axis=1).detach().cpu().numpy()
                batch_results['full map loss'] = map_loss.detach().cpu().numpy()
                # batch_results['count map loss'] = count_map_loss.detach().cpu().numpy()
            except:
                # batch_results['map loss'] = np.ones(loss.shape) * -1
                batch_results['full map loss'] = np.ones(loss.shape) * -1
                batch_results['count map loss'] = np.ones(loss.shape) * -1
            batch_results['num loss'] = num_loss.detach().cpu().numpy()
            # batch_results['shape loss'] = shape_loss.detach().cpu().numpy() if self.config.learn_shape else -1
            batch_results['epoch'] = ep
            test_results = pd.concat((test_results, batch_results))

            n_correct += correct.sum().item()
            # correct_map += (torch.round(torch.sigmoid(map)).eq(all_loc)*1.0).mean().item()
            correct_map += get_f1(map, all_loc, self.task_type)
            epoch_loss += loss.mean().item()
            num_epoch_loss += num_loss.mean().item()
            count_map_epoch_loss += map_loss_to_add
            # class-specific analysis and confusion matrix
            if self.config.use_loss != 'map':
                confusion_matrix = self.update_confusion(target, pred, num_dist, confusion_matrix)

        # These two lines should be the same
        # map_epoch_loss / len(loader.dataset)
        # test_results['map loss'].mean()

        accuracy = 100. * (n_correct/len(loader.dataset))
        map_acc = 100 * (correct_map/(len(loader)))
        epoch_loss /= len(loader)
        num_epoch_loss /= len(loader)
        # map_epoch_loss /= len(loader)
        if config.use_loss == 'num':
            # map_epoch_loss /= len(loader)
            count_map_epoch_loss /= len(loader)
        else:
            count_map_epoch_loss /= len(loader.dataset)
        map_epoch_loss = (count_map_epoch_loss, -1)
        shape_epoch_loss = -1
        return (epoch_loss, num_epoch_loss, accuracy, shape_epoch_loss,
                map_epoch_loss, test_results, confusion_matrix, map_acc)
    
    def train(self, loader, ep):
        self.model.train()
        noreduce = False
        correct = 0
        correct_map = 0
        epoch_loss = 0
        num_epoch_loss = 0
        # map_epoch_loss = 0
        count_map_epoch_loss = 0
        shape_epoch_loss = 0
        for i, (_, input, target, _, locations, _) in enumerate(loader):
            input = input.to(self.config.device)
            # assert all(locations.sum(dim=1) == target)
            self.model.zero_grad()
            input_dim = input.shape[0]
            n_glimpses = self.config.n_glimpses
            hidden = self.model.initHidden(input_dim)
            hidden = hidden.to(self.config.device)

            for t in range(n_glimpses):
                pred_num, _, map, hidden, _, _ = self.model(input, hidden)
            losses, pred = self.get_losses(pred_num, target, map, locations, ep, noreduce)
            loss, num_loss, _, map_loss_to_add = losses
            loss.backward()
            # Debugging code to monitor gradient norm at each layer
            # if i == len(loader) - 1:
            #     for name, layer in self.model.named_parameters():
            #         if layer.grad is not None:
            #             print(f'{name}:\t\t{layer.grad.norm().item():.4f}')
            #         else:
            #             print(f'{name}:\t\tgrad is None')
            
            nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip_norm)
            self.optimizer.step()

            correct += pred.eq(target.view_as(pred)).sum().item()
            # correct_map += (torch.round(torch.sigmoid(map)).eq(locations)*1.0).mean().item()
            correct_map += get_f1(map, locations, self.task_type)
            epoch_loss += loss.item()
            num_epoch_loss += num_loss.item()
            # if not isinstance(map_loss_to_add, int):
                # map_loss_to_add = map_loss_to_add.item()
            count_map_epoch_loss += map_loss_to_add
            # count_map_epoch_loss += count_map_loss_to_add
        
        accuracy = 100. * (correct/len(loader.dataset))
        map_acc = 100 * (correct_map/(len(loader)))
        epoch_loss /= i+1
        if self.scheduler is not None:
            self.scheduler.step()
        # self.scheduler.step(epoch_loss)
        # self.scheduler.step(accuracy)
        num_epoch_loss /= i+1
        # full_map_epoch_loss /= len(loader)
        count_map_epoch_loss /= i+1
        map_epoch_loss = (count_map_epoch_loss, -1)
        shape_epoch_loss = -1
        return epoch_loss, num_epoch_loss, accuracy, shape_epoch_loss, map_epoch_loss, map_acc


class RecurrentTrainerDistract(RecurrentTrainer, TrainerDistract):
    def __init__(self, model, loaders, config):
        super().__init__(model, loaders, config)

class TorchRNNTrainer(Trainer):
    @torch.no_grad()
    def test(self, loader, ep):
        noreduce = True  # because we want per image predictions not just mean
        self.model.eval()
        config = self.config
        device = config.device
        n_correct = 0
        epoch_loss = 0
        num_epoch_loss = 0
        count_map_epoch_loss = 0
        shape_epoch_loss = 0
        confusion_matrix = None
        test_results = pd.DataFrame()
        # for i, (input, target, locations, shape_label, pass_count) in enumerate(loader):
        for i, (_, xy, pix, target, num_dist, all_loc, shape_label, pass_count) in enumerate(loader):
            xy = xy.to(device)
            pix = pix.to(device)
            n_glimpses = xy.shape[1]
            batch_results = pd.DataFrame()
            # hidden = self.model.initHidden(input_dim)
            # hidden = hidden.to(device)
            hidden = None
            for t in range(n_glimpses):
                pred_num, pred_shape, map, hidden, _, _ = self.model(xy[:, t], pix[:, t, :], hidden)
                if config.learn_shape:
                    shape_loss_mse = criterion_mse(pred_shape, shape_label[:, t, :])#*10
                    shape_loss_ce = criterion(pred_shape, shape_label[:, t, :])
                    shape_loss = shape_loss_mse#+ shape_loss_ce
                    shape_epoch_loss += shape_loss.item()
                else:
                    shape_epoch_loss += -1
            losses, pred = self.get_losses(pred_num, target, map, all_loc, ep, noreduce)
            # pred_num, pred_shape, map, _, _, _ = self.model(input)
            # losses, pred = self.get_losses(pred_num[:,-1,:], target, map[:, -1, :], all_loc, ep, noreduce)
            loss, num_loss, map_loss, map_loss_to_add = losses
            correct = pred.eq(target.view_as(pred))
            batch_results['pass count'] = pass_count.detach().cpu().numpy()
            batch_results['correct'] = correct.cpu().numpy()
            batch_results['predicted'] = pred.detach().cpu().numpy()
            batch_results['true'] = target.detach().cpu().numpy()
            batch_results['loss'] = loss.detach().cpu().numpy()
            try:
                # Somehow before it was like just the first column was going
                # into batch_results, so just map loss for the first out of
                # nine location, instead of the average over all locations.
                # batch_results['map loss'] = map_loss.mean(axis=1).detach().cpu().numpy()
                # batch_results['map loss'] = map_loss.mean(axis=1).detach().cpu().numpy()
                batch_results['full map loss'] = map_loss.detach().cpu().numpy()
                # batch_results['count map loss'] = count_map_loss.detach().cpu().numpy()
            except:
                # batch_results['map loss'] = np.ones(loss.shape) * -1
                batch_results['full map loss'] = np.ones(loss.shape) * -1
                batch_results['count map loss'] = np.ones(loss.shape) * -1
            batch_results['num loss'] = num_loss.detach().cpu().numpy()
            batch_results['shape loss'] = -1 #shape_loss.detach().cpu().numpy() if self.config.learn_shape else -1
            batch_results['epoch'] = ep
            test_results = pd.concat((test_results, batch_results))

            n_correct += pred.eq(target.view_as(pred)).sum().item()
            epoch_loss += loss.mean().item()
            num_epoch_loss += num_loss.mean().item()
            # if not isinstance(map_loss_to_add, int):
            #     map_loss_to_add = map_loss_to_add.item()
            count_map_epoch_loss += map_loss_to_add
            # class-specific analysis and confusion matrix
            # c = (pred.squeeze() == target)
            if self.config.use_loss != 'map':
                confusion_matrix = self.update_confusion(target, pred, num_dist, confusion_matrix)

        # These two lines should be the same
        # map_epoch_loss / len(loader.dataset)
        # test_results['map loss'].mean()

        accuracy = 100. * (n_correct/len(loader.dataset))
        epoch_loss /= len(loader)
        num_epoch_loss /= len(loader)
        # map_epoch_loss /= len(loader)
        if config.use_loss == 'num':
            # map_epoch_loss /= len(loader)
            count_map_epoch_loss /= len(loader)
        else:
            count_map_epoch_loss /= len(loader.dataset)
        map_epoch_loss = (count_map_epoch_loss, -1)
        shape_epoch_loss /= len(loader) * n_glimpses

        return (epoch_loss, num_epoch_loss, accuracy, shape_epoch_loss,
                map_epoch_loss, test_results, confusion_matrix)
    
    def train(self, loader, ep):
        self.model.train()
        noreduce = False
        config = self.config
        correct = 0
        correct_map = 0
        epoch_loss = 0
        num_epoch_loss = 0
        # map_epoch_loss = 0
        count_map_epoch_loss = 0
        shape_epoch_loss = 0
        accuracy=0

        for i, (_, xy, pix, target, num_dist, locations, shape_label, _) in enumerate(loader):
            # assert all(locations.sum(dim=1) == target)
            # input = input.to(config.device)
            xy = xy.to(config.device)
            pix = pix.to(config.device)
            n_glimpses = xy.shape[1]
            if self.shuffle:
                new_order = torch.randperm(n_glimpses)
                # Shuffle glimpse order on each batch
                # for i, row in enumerate(input):
                    # input[i, :, :] = row[torch.randperm(seq_len), :]
                xy = xy[:, new_order, :]
                pix = pix[:, new_order, :]
                shape_label = shape_label[:, new_order, :]

            self.model.zero_grad()
            # hidden = self.model.initHidden(input_dim)
            # hidden = hidden.to(config.device)
            hidden = None
            for t in range(n_glimpses):
                pred_num, pred_shape, map, hidden, _, _ = self.model(xy[:, t], pix[:, t, :], hidden)
                if config.learn_shape:
                    shape_loss_mse = criterion_mse(pred_shape, shape_label[:, t, :])#*10
                    shape_loss_ce = criterion(pred_shape, shape_label[:, t, :])
                    shape_loss = shape_loss_mse #+ shape_loss_ce
                    shape_epoch_loss += shape_loss.item()
                    shape_loss.backward(retain_graph=True)
                else:
                    shape_epoch_loss += -1
            losses, pred = self.get_losses(pred_num, target, map, locations, ep, noreduce)
            
            loss, num_loss, map_loss, map_loss_to_add = losses

            loss.backward()
            nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip_norm)
            self.optimizer.step()

            correct += pred.eq(target.view_as(pred)).sum().item()
            # correct_map += (torch.round(torch.sigmoid(map)).eq(locations)*1.0).mean().item()
            correct_map += get_f1(map, locations, self.task_type)
            
            epoch_loss += loss.item()
            num_epoch_loss += num_loss.item()
            # if not isinstance(map_loss_to_add, int):
                # map_loss_to_add = map_loss_to_add.item()
            count_map_epoch_loss += map_loss_to_add
            # count_map_epoch_loss += count_map_loss_to_add 
        accuracy = 100. * (correct/len(loader.dataset))
        map_acc = 100 * (correct_map/(len(loader)))
        epoch_loss /= len(loader)
        num_epoch_loss /= len(loader)
        if self.scheduler is not None:
            self.scheduler.step()
        # self.scheduler.step(epoch_loss)
        # self.scheduler.step(accuracy)
        # full_map_epoch_loss /= len(loader)
        count_map_epoch_loss /= len(loader)
        map_epoch_loss = (count_map_epoch_loss, -1)
        shape_epoch_loss /= len(loader) * n_glimpses
        return epoch_loss, num_epoch_loss, accuracy, shape_epoch_loss, map_epoch_loss, map_acc

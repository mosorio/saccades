"""Multi-field glimpse evidence + partial-coverage recoverability check.

Used by `datasets/dataset_generator.py` for `--symbolic_target_format=multifield` and
`--coverage=partial`. Both halves are pure functions of grid geometry / glimpse coordinates /
per-slot feature maps -- no coupling to this project's own dataset or scene classes, and no
caching/parallelism infrastructure (not needed at our dataset scale).
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

# --------------------------------------------------------------------------- #
# Multi-field glimpse evidence
# --------------------------------------------------------------------------- #

DEFAULT_MULTIFIELD = {"type": "multifield", "fovea_plateau": 0.5, "ring_centres": [1.0, 2.0, 4.0], "n_sectors": 8}
OPTIONAL_MULTIFIELD = ("ring_outer_plateau",)  # left out of the canonical settings when not given


def glimpse_config(cfg: dict | None) -> dict:
    """The canonical glimpse settings: {"type": "singlefield"} or {"type": "multifield", "fovea_plateau" (float),
    "ring_centres" (floats, increasing), "n_sectors" (int), optionally "ring_outer_plateau" (float > the last ring
    centre)}, multi-field keys left out taken from DEFAULT_MULTIFIELD (the optional key: left out)."""
    cfg = dict(cfg or {"type": "singlefield"})
    if "type" not in cfg:
        raise ValueError(f"glimpse settings need a 'type' ('singlefield' or 'multifield'): {cfg}")
    if cfg["type"] == "singlefield":
        if set(cfg) != {"type"}:
            raise ValueError(f"the single-field glimpse has no settings besides 'type': {cfg}")
        return {"type": "singlefield"}
    if cfg["type"] != "multifield":
        raise ValueError(f"unknown glimpse type {cfg['type']!r} ('singlefield' or 'multifield')")
    unknown = set(cfg) - set(DEFAULT_MULTIFIELD) - set(OPTIONAL_MULTIFIELD)
    if unknown:
        raise ValueError(f"unknown multi-field glimpse settings {sorted(unknown)} "
                         f"(known: {sorted(DEFAULT_MULTIFIELD) + list(OPTIONAL_MULTIFIELD)})")
    cfg = {**DEFAULT_MULTIFIELD, **cfg}
    out = {"type": "multifield", "fovea_plateau": float(cfg["fovea_plateau"]),
           "ring_centres": [float(c) for c in cfg["ring_centres"]], "n_sectors": int(cfg["n_sectors"])}
    c = out["ring_centres"]
    if not c or any(b <= a for a, b in zip([out["fovea_plateau"], *c], c)) or out["fovea_plateau"] <= 0 \
            or out["n_sectors"] < 1 or out["n_sectors"] != cfg["n_sectors"]:
        raise ValueError(f"multi-field glimpse: need 0 < fovea_plateau < ring_centres (increasing), n_sectors >= 1 "
                         f"(an integer): {cfg}")
    if cfg.get("ring_outer_plateau") is not None:
        out["ring_outer_plateau"] = float(cfg["ring_outer_plateau"])
        if out["ring_outer_plateau"] <= c[-1]:
            raise ValueError(f"multi-field glimpse: ring_outer_plateau must exceed the last ring centre: {cfg}")
    return out


def n_fields(glimpse_cfg: dict | None) -> int:
    if not glimpse_cfg or glimpse_cfg.get("type", "singlefield") == "singlefield":
        return 1
    return 1 + len(glimpse_cfg["ring_centres"]) * int(glimpse_cfg["n_sectors"])


def _raised_cos(u):
    """cos^2(pi/2 * u) for |u| < 1, else 0 (a window over [-1, 1] that sums to 1 with copies shifted by 1)."""
    u = np.abs(u)
    return np.where(u < 1, np.cos(0.5 * np.pi * np.minimum(u, 1)) ** 2, 0.0)


def multifield_weights(dx: np.ndarray, dy: np.ndarray, cfg: dict) -> np.ndarray:
    """Field weights (..., n_fields) of objects at offsets (dx, dy) from the gaze, in slots.
    Field order: fovea, then ring 0 sectors 0..S-1, ring 1 sectors 0..S-1, ..."""
    e = np.hypot(dx, dy)
    centres = np.asarray(cfg["ring_centres"], dtype=float)
    plateau = float(cfg["fovea_plateau"])
    factor = centres[-1] / centres[-2] if len(centres) > 1 else 2.0
    le = np.log(np.maximum(e, 1e-12))
    knots = np.log(np.concatenate([[plateau], centres, [centres[-1] * factor]]))
    radial = []
    fovea = np.where(e <= plateau, 1.0, _raised_cos((le - knots[0]) / (knots[1] - knots[0])))
    radial.append(np.where(e <= plateau, 1.0, np.where(le < knots[1], fovea, 0.0)))
    outer = cfg.get("ring_outer_plateau")
    for r in range(len(centres)):
        lo, mid, hi = knots[r], knots[r + 1], knots[r + 2]
        rising = _raised_cos((le - mid) / (mid - lo))
        if outer is not None and r == len(centres) - 1:
            p = np.log(float(outer))
            falling = np.where(le <= p, 1.0, _raised_cos((le - p) / (hi - mid)))
        else:
            falling = _raised_cos((le - mid) / (hi - mid))
        radial.append(np.where(le <= mid, np.where(le > lo, rising, 0.0), falling))
    radial = np.stack(radial, -1)  # (..., 1 + n_rings)

    s = int(cfg["n_sectors"])
    width = 2 * np.pi / s
    theta = np.arctan2(dy, dx)
    centres_t = np.arange(s) * width
    dtheta = np.angle(np.exp(1j * (theta[..., None] - centres_t)))
    angular = _raised_cos(dtheta / width)  # (..., s)
    rings = radial[..., 1:, None] * angular[..., None, :]
    return np.concatenate([radial[..., :1], rings.reshape(*rings.shape[:-2], -1)], -1)


def multifield_evidence(gaze_xy: np.ndarray, fmap: np.ndarray, n_values: int, n_slots: int, input_cfg: dict,
                      dtype=np.float32, fovea_only: bool = False) -> np.ndarray:
    """(T, n_fields * n_values) multi-field evidence of one scene: field f, value v = summed weight of the objects of
    value v in field f. gaze_xy (T, 2) in the 0-1 gaze coordinates; fmap (n_slots,) values with n_values = absent."""
    cfg = input_cfg["glimpse"]
    side = int(round(np.sqrt(n_slots)))
    g = input_cfg["where_xy_granularity"]
    slot = g / (side * g - 1)
    occ = np.flatnonzero(fmap != n_values)
    nf = n_fields(cfg)
    out = np.zeros((len(gaze_xy), nf, n_values), dtype=np.float64)
    if len(occ):
        obj_xy = np.stack([(occ % side) * g + (g - 1) / 2, (occ // side) * g + (g - 1) / 2], -1) / (side * g - 1)
        d = (obj_xy[None, :, :] - gaze_xy[:, None, :]) / slot  # (T, n_obj, 2), in slots
        w = multifield_weights(d[..., 0], d[..., 1], cfg)  # (T, n_obj, n_fields)
        onehot = np.eye(n_values)[fmap[occ]]  # (n_obj, n_values)
        out = np.einsum("tof,ov->tfv", w, onehot)
    if fovea_only:
        out[:, 1:, :] = 0.0
    return out.reshape(len(gaze_xy), nf * n_values).astype(dtype)


def kernel_table(glimpse_cfg: dict, n_slots: int) -> np.ndarray:
    """K (gaze slot, object slot, field) for slot-centred gaze. Multi-field only (our only use case)."""
    side = int(round(np.sqrt(n_slots)))
    xy = np.stack([np.arange(n_slots) % side, np.arange(n_slots) // side], 1).astype(float)
    d_slots = xy[None, :, :] - xy[:, None, :]  # (gaze, object, 2): object position relative to the gaze, in slots
    return multifield_weights(d_slots[..., 0], d_slots[..., 1], glimpse_cfg)


# --------------------------------------------------------------------------- #
# Partial coverage: MILP-based recoverability check
# --------------------------------------------------------------------------- #
# No result caching here -- if per-scene MILP solve time makes generation too slow, add simple
# caching keyed on (shape_map, N).


def _constraints(feature_maps: list[np.ndarray], n_values: list[int], fix: np.ndarray, K: np.ndarray, tol: float):
    """The ideal observer's integer program for one scene and set of fixated slots: (A (csr), lo, hi, unk, unfixated,
    offsets). Variables: o[u] (slot unk[u] occupied), then per feature i the indicators [slot unk[u] holds value v] at
    offsets[i] + u * n_values[i] + v. Rows: per unknown slot and feature, exactly one value if occupied (o[u] =
    sum_v); per distinct gaze g, field f (with some unknown slot in it), feature i and value v, the residual
    evidence after the fixated objects, within tol."""
    n_slots = feature_maps[0].shape[0]
    occ = np.flatnonzero(feature_maps[0] != n_values[0])
    unk = np.setdiff1d(np.arange(n_slots), fix)
    unfixated = np.setdiff1d(occ, fix)
    nu, nfeat = len(unk), len(feature_maps)
    nv_arr = np.asarray(n_values)
    offsets = np.cumsum([nu] + [nu * nv for nv in n_values])
    nvar = int(offsets[-1])
    rows, cols, vals = [], [], []
    u = np.arange(nu)
    for i, nv in enumerate(n_values):
        r = u * nfeat + i
        rows += [r, np.repeat(r, nv)]
        cols += [u, (offsets[i] + u[:, None] * nv + np.arange(nv)).ravel()]
        vals += [-np.ones(nu), np.ones(nu * nv)]
    n_onehot = nu * nfeat
    W = K[np.ix_(fix, unk)]  # (G, U, F)
    gi, fi = np.nonzero(W.any(1))
    Wb = W[gi, :, fi]  # (B, U)
    nrv = int(nv_arr.sum())
    vstart = np.concatenate([[0], np.cumsum(nv_arr)[:-1]])
    bb, uu = np.nonzero(Wb)
    w = Wb[bb, uu]
    resid = np.empty((len(gi), nrv))
    for i, (fm, nv) in enumerate(zip(feature_maps, n_values)):
        for v in range(nv):
            r = n_onehot + np.arange(len(gi)) * nrv + vstart[i] + v
            rows.append(r[bb])
            cols.append(offsets[i] + uu * nv + v)
            vals.append(w)
            slots = unfixated[fm[unfixated] == v]
            if len(slots) < 8:
                s = K[np.ix_(fix, slots)].sum(1) if len(slots) else np.zeros((len(fix), K.shape[-1]))
                resid[:, vstart[i] + v] = s[gi, fi]
            else:
                resid[:, vstart[i] + v] = [K[fix[g], slots, f].sum() for g, f in zip(gi, fi)]
    n_rows = n_onehot + len(gi) * nrv
    A = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols).astype(np.int64))),
                   shape=(n_rows, nvar)).tocsr()
    A.sort_indices()
    r = resid.ravel()
    lo = np.concatenate([np.zeros(n_onehot), r - tol])
    hi = np.concatenate([np.zeros(n_onehot), r + tol])
    return A, lo, hi, unk, unfixated, offsets


def _identifiable(status: int):
    """The solver status of "a consistent map differs" -> identifiable: True (infeasible: no such map), False (one
    exists), None (time limit or solver failure: unknown; treated as not identifiable)."""
    return {2: True, 0: False}.get(int(status))


def recoverable(feature_maps, n_values, occupied_slots, excluded, K, tol, time_limit: float = 20.0) -> bool:
    """Whether every excluded object is identified from the glimpses of the other objects: one integer program, "is
    there a consistent map in which some excluded object differs (absent, or some feature value)?". A timeout or
    solver failure counts as not recoverable."""
    if len(excluded) == 0:
        return True
    fixated = np.setdiff1d(occupied_slots, excluded)
    fix = np.unique(np.asarray(fixated, dtype=np.int64))
    A, lo, hi, unk, unfixated, offsets = _constraints(feature_maps, n_values, fix, K, tol)
    nvar, nfeat = int(offsets[-1]), len(feature_maps)
    u = np.searchsorted(unk, unfixated)
    differ = np.zeros(nvar)
    for i, fm in enumerate(feature_maps):
        differ[offsets[i] + u * n_values[i] + fm[unfixated]] = 1
    res = milp(c=np.zeros(nvar), integrality=np.ones(nvar), bounds=Bounds(0, 1),
               constraints=[LinearConstraint(A, lo, hi), LinearConstraint(differ[None], 0, nfeat * len(unfixated) - 1)],
               options={"time_limit": time_limit})
    return _identifiable(res.status) is True


def maximal_recoverable_sets(feature_maps, n_values, K, tol, k_max, n_sets, rng) -> np.ndarray:
    """(n_sets, n_slots) bool: greedily grown maximal recoverable exclusions of one scene (at most k_max objects)."""
    occ = np.flatnonzero(feature_maps[0] != n_values[0])
    out = np.zeros((n_sets, feature_maps[0].shape[0]), dtype=bool)
    for i in range(n_sets):
        excl = []
        for o in rng.permutation(occ):
            if len(excl) >= k_max:
                break
            cand = excl + [int(o)]
            if recoverable(feature_maps, n_values, occ, cand, K, tol):
                excl = cand
        out[i, excl] = True
    return out

"""Model-free, fixed-size HiFi trajectory descriptors and bounded candidate matching."""

from __future__ import annotations

import numpy as np

FEATURE_VERSION = "hifi-dct256-v1"
POSITION = [0, 1, 2, 10, 11, 12]
ROTATION = [3, 4, 5, 6, 7, 8, 13, 14, 15, 16, 17, 18]
GRIPPER = [9, 19]
# Orthonormal DCT-II, divided by sqrt(samples): constant curves retain their units.
_t = np.arange(128) + 0.5
BASIS = np.cos(np.pi * np.arange(24)[:, None] * _t / 128) * np.sqrt(2) / 128
BASIS[0] /= np.sqrt(2)


def describe(
    state, valid, fps, *, alignment="none", min_valid_ratio=0.95, max_gap_frames=5
):
    """Return 256 float32 values, quality, and eligibility; never bridge long gaps."""
    x = np.asarray(state, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != 20 or not len(x):
        raise ValueError("HiFi state must have shape [T,20], right10 then left10")
    if not np.isfinite(fps) or fps <= 0 or alignment not in ("none", "translation"):
        raise ValueError("invalid fps or alignment")
    valid = np.asarray(valid)
    if valid.ndim == 2 and valid.shape[1] in (1, 20):
        valid = (valid == 1).all(axis=1)
    if valid.ndim != 1 or len(valid) != len(x):
        raise ValueError("state validity length mismatch")
    good = (valid == 1) & np.isfinite(x).all(axis=1)
    # Validate/orthogonalize the first two rotation rows on both hands.
    x = x.copy()
    for start in (3, 13):
        a, b = x[:, start : start + 3], x[:, start + 3 : start + 6]
        na = np.linalg.norm(a, axis=1)
        a = a / np.maximum(na[:, None], 1e-12)
        b = b - (a * b).sum(axis=1)[:, None] * a
        nb = np.linalg.norm(b, axis=1)
        good &= (na > 1e-8) & (nb > 1e-8)
        x[:, start : start + 3] = a
        x[:, start + 3 : start + 6] = b / np.maximum(nb[:, None], 1e-12)
    quality = float(good.mean())
    edges = np.flatnonzero(np.diff(np.r_[False, ~good, False]))
    longest_gap = max((b - a for a, b in edges.reshape(-1, 2)), default=0)
    if good.sum() < 2 or quality < min_valid_ratio or longest_gap > max_gap_frames:
        return np.zeros(256, dtype=np.float32), quality, False
    times = np.flatnonzero(good)
    grid = np.linspace(0, len(x) - 1, 128)
    y = np.column_stack([np.interp(grid, times, x[good, d]) for d in range(20)])
    if alignment == "translation":
        origin = (y[0, :3] + y[0, 10:13]) / 2
        y[:, :3] -= origin
        y[:, 10:13] -= origin
    coeff = np.concatenate(
        [
            (BASIS[:k] @ y[:, dims]).T.ravel()
            for dims, k in ((POSITION, 16), (ROTATION, 8), (GRIPPER, 24))
        ]
    )
    duration = (len(x) - 1) / fps
    paths, displacements, speeds = [], [], []
    for start in (0, 10):
        step = np.linalg.norm(np.diff(y[:, start : start + 3], axis=0), axis=1)
        paths.append(step.sum())
        displacements.append(
            np.linalg.norm(y[-1, start : start + 3] - y[0, start : start + 3])
        )
        speed = step / (duration / 127)
        speeds.extend([speed.mean(), np.quantile(speed, 0.95)])
    switches = []
    for d in GRIPPER:
        # Fixed hysteresis in radians: small tracking noise does not count as an event.
        anchor, count = y[0, d], 0
        direction = 0
        for value in y[:, d]:
            delta = value - anchor
            if abs(delta) >= 0.05:
                new = 1 if delta > 0 else -1
                count += new != direction
                direction, anchor = new, value
        switches.append(count)
    distance = np.linalg.norm(y[:, :3] - y[:, 10:13], axis=1)
    stats = [
        duration,
        *paths,
        *displacements,
        *speeds,
        *switches,
        distance.mean(),
        distance.std(),
        distance.min(),
        distance.max(),
        quality,
    ]
    return np.r_[coeff, stats].astype(np.float32), quality, True


def normalize(features, eligible):
    """Global per-coordinate robust scales; quality ranks representatives only."""
    sample = features[np.flatnonzero(eligible)[:: max(1, int(eligible.sum()) // 50000)]]
    if not len(sample):
        return features.copy(), np.zeros(256), np.ones(256)
    q1, center, q99 = np.quantile(sample, [0.01, 0.5, 0.99], axis=0)
    # Floors avoid amplifying constant-channel roundoff and tiny tracking noise.
    floor = np.r_[
        np.full(96, 0.01),
        np.full(96, 0.02),
        np.full(48, 0.02),
        [
            1,
            0.01,
            0.01,
            0.01,
            0.01,
            0.01,
            0.01,
            0.01,
            0.01,
            1,
            1,
            0.01,
            0.01,
            0.01,
            0.01,
            1,
        ],
    ]
    scale = np.maximum(q99 - q1, floor)
    result = np.ascontiguousarray((features - center) / scale, dtype=np.float32)
    result[:, 255] = 0
    return result, center, scale


def select_representatives(
    features,
    quality,
    eligible,
    threshold,
    *,
    backend="faiss",
    candidate_k=20,
    batch_size=2048,
    threads=8,
):
    """Greedy quality-first selection; every drop directly matches a retained row.

    Approximate bounded candidates can miss duplicates, but never create a
    transitive deletion. Distances are RMS in normalized descriptor coordinates.
    """
    n = len(features)
    representative = np.arange(n, dtype=np.int64)
    distances = np.zeros(n, dtype=np.float32)
    ids = np.flatnonzero(eligible)
    if len(ids) < 2:
        return representative, distances
    x = np.ascontiguousarray(features[ids], dtype=np.float32)
    k = min(candidate_k + 1, len(ids))
    if backend == "faiss":
        try:
            import faiss
        except ImportError as exc:
            raise ValueError(
                "install data-filter-pipeline[similarity] for FAISS"
            ) from exc
        faiss.omp_set_num_threads(threads)
        index = faiss.IndexHNSWFlat(256, 16)
        index.hnsw.efConstruction = 80
        index.hnsw.efSearch = max(64, k)
        # Single-threaded insertion gives stable graph construction.
        faiss.omp_set_num_threads(1)
        index.add(x)
        faiss.omp_set_num_threads(threads)
        search = lambda q: index.search(q, k)[1]
    elif backend == "exact":
        if len(ids) > 10000:
            raise ValueError("exact backend limited to 10000 eligible episodes")

        def search(q):
            d = (q * q).sum(1)[:, None] + (x * x).sum(1)[None, :] - 2 * q @ x.T
            return np.argsort(d, axis=1, kind="stable")[:, :k]

    else:
        raise ValueError("backend must be faiss|exact")
    neighbors = np.empty((len(ids), k), dtype=np.int64)
    for start in range(0, len(ids), batch_size):
        neighbors[start : start + batch_size] = search(x[start : start + batch_size])
    retained = np.zeros(len(ids), dtype=bool)
    for i in np.lexsort((ids, -quality[ids])):
        candidates = neighbors[i]
        candidates = candidates[candidates >= 0]
        candidates = candidates[retained[candidates]]
        if len(candidates):
            d = np.sqrt(np.mean((x[candidates] - x[i]) ** 2, axis=1))
            order = np.lexsort((ids[candidates], d))
            best = order[0]
            if d[best] <= threshold:
                representative[ids[i]] = ids[candidates[best]]
                distances[ids[i]] = d[best]
                continue
        retained[i] = True
    return representative, distances

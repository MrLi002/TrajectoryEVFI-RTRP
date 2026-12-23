"""Raw event IO and signed temporal voxel grids. Columns: x, y, t, p."""

import numpy as np


def load_events(paths, coordinate_scale=1.0, width=None, height=None):
    if coordinate_scale <= 0:
        raise ValueError("coordinate_scale must be positive")
    arrays = []
    for path in paths:
        with np.load(path, allow_pickle=False) as data:
            tkey = "timestamp" if "timestamp" in data else "t"
            pkey = "polarity" if "polarity" in data else "p"
            if not all(key in data for key in ("x", "y", tkey, pkey)):
                raise ValueError(f"{path}: expected x, y, t/p or timestamp/polarity arrays")
            cols = [
                np.asarray(data[key]).reshape(-1).astype(np.float64) for key in ("x", "y", tkey, pkey)
            ]
            if len({len(x) for x in cols}) != 1:
                raise ValueError(f"{path}: event arrays have unequal lengths")
            item = np.stack(cols, axis=1)
        item[:, :2] /= coordinate_scale
        item[:, 3] = np.where(item[:, 3] > 0, 1, -1)
        valid = np.isfinite(item).all(1) & (item[:, 0] >= 0) & (item[:, 1] >= 0)
        if width is not None:
            valid &= item[:, 0] < width
        if height is not None:
            valid &= item[:, 1] < height
        arrays.append(item[valid])
    events = np.concatenate(arrays) if arrays else np.empty((0, 4), dtype=np.float64)
    if len(events) > 1 and np.any(np.diff(events[:, 2]) < 0):
        events = events[np.argsort(events[:, 2], kind="stable")]
    return events


def temporal_bounds(events):
    return (float(events[0, 2]), float(events[-1, 2])) if len(events) else (0.0, 0.0)


def crop_events(events, top, left, height, width):
    valid = (
        (events[:, 0] >= left)
        & (events[:, 0] < left + width)
        & (events[:, 1] >= top)
        & (events[:, 1] < top + height)
    )
    result = events[valid].copy()
    result[:, 0] -= left
    result[:, 1] -= top
    return result


def reverse_events(events, bounds=None):
    """Reverse physical time AND polarity; return independent storage."""
    start, end = temporal_bounds(events) if bounds is None else bounds
    result = events[::-1].copy()
    result[:, 2] = end - result[:, 2]
    result[:, 3] *= -1
    return result, (0.0, end - start)


def to_voxel_grid(events, num_bins, height, width, bounds=None):
    """CBMNet convention: integer spatial bins and linear temporal interpolation.

    Bounds are determined before a training crop to avoid changing the physical
    time normalization when spatially cropping a sample. Empty intervals are zero.
    No count normalization or standardization is applied.
    """
    if num_bins < 2:
        raise ValueError("num_bins must be at least 2")
    grid = np.zeros((num_bins, height, width), np.float32)
    if not len(events):
        return grid
    start, end = temporal_bounds(events) if bounds is None else bounds
    times = (
        np.zeros(len(events))
        if end <= start
        else (events[:, 2] - start) / (end - start) * (num_bins - 1)
    )
    valid = (
        np.isfinite(events).all(1)
        & (times >= -1e-7)
        & (times <= num_bins - 1 + 1e-7)
        & (events[:, 0] >= 0)
        & (events[:, 0] < width)
        & (events[:, 1] >= 0)
        & (events[:, 1] < height)
    )
    ev = events[valid]
    times = np.clip(times[valid], 0, num_bins - 1)
    lo = np.floor(times).astype(np.int64)
    frac = times - lo
    x, y = ev[:, 0].astype(np.int64), ev[:, 1].astype(np.int64)
    pol = np.where(ev[:, 3] > 0, 1.0, -1.0)
    np.add.at(grid, (lo, y, x), (pol * (1 - frac)).astype(np.float32))
    upper = lo + 1 < num_bins
    np.add.at(grid, (lo[upper] + 1, y[upper], x[upper]), (pol[upper] * frac[upper]).astype(np.float32))
    return grid


def make_voxels(left_events, right_events, num_bins, height, width, crop=None):
    lb, rb = temporal_bounds(left_events), temporal_bounds(right_events)
    if crop is not None:
        left_events = crop_events(left_events, *crop)
        right_events = crop_events(right_events, *crop)
    reversed_left, reverse_bounds = reverse_events(left_events, lb)
    return {
        "event_input_0t": to_voxel_grid(left_events, num_bins, height, width, lb),
        "event_input_t0": to_voxel_grid(reversed_left, num_bins, height, width, reverse_bounds),
        "event_input_t1": to_voxel_grid(right_events, num_bins, height, width, rb),
    }

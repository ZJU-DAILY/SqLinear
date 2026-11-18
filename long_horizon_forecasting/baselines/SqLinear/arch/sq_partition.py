import numpy as np
import pandas as pd


def read_meta(path):
    meta = pd.read_csv(path)
    lat = meta['Lat'].values
    lng = meta['Lng'].values
    locations = np.stack([lat, lng], 0)
    return locations


def square_partition(points, C=8):
    """
    Recursive square partitioning (no padding needed).

    Args:
        points: numpy array of shape (N, 2), each row is [lng, lat]
        C: capacity per patch

    Returns:
        patches: list of arrays, each contains indices of points in that patch
    """
    patches = []

    def recursive_split(indices):
        if len(indices) <= C:
            patches.append(indices)
            return
        sub_points = points[indices]
        min_xy = sub_points.min(axis=0)
        max_xy = sub_points.max(axis=0)
        span = max_xy - min_xy
        major_axis = np.argmax(span)

        sorted_idx = np.argsort(sub_points[:, major_axis])
        sorted_indices = indices[sorted_idx]

        N = len(sorted_indices)
        candidates = [i for i in range(C, N, C)]
        if not candidates:
            split_idx = N // 2
        else:
            mid = N // 2
            split_idx = min(candidates, key=lambda x: abs(x - mid))

        recursive_split(sorted_indices[:split_idx])
        recursive_split(sorted_indices[split_idx:])

    recursive_split(np.arange(len(points)))
    return patches


def reorderData(metapath, adjpath, capacity):
    """
    Square partition based reordering (no padding, variable patch sizes).

    Args:
        metapath: path to meta CSV with Lat/Lng columns
        adjpath: path to adjacency matrix (unused, kept for interface compatibility)
        capacity: max points per patch

    Returns:
        ori_parts_idx, reo_parts_idx, reo_all_idx
    """
    locations = read_meta(metapath)
    parts_idx = square_partition(locations.T, C=capacity)

    ori_parts_idx = np.array([], dtype=int)
    reo_parts_idx = np.array([], dtype=int)
    reo_all_idx = np.array([], dtype=int)

    current_offset = 0
    for part_idx in parts_idx:
        part_size = part_idx.shape[0]
        local_reo_idx = np.arange(part_size) + current_offset

        reo_parts_idx = np.concatenate([reo_parts_idx, local_reo_idx])
        ori_parts_idx = np.concatenate([ori_parts_idx, part_idx])
        reo_all_idx = np.concatenate([reo_all_idx, part_idx])

        current_offset += part_size

    return ori_parts_idx, reo_parts_idx, reo_all_idx

import numpy as np


def spatiotemporal_idw(cube, nan_threshold=0.50,
                        alpha=1.0, beta=1.0):
    T, P, _, C = cube.shape
    nan_frac = np.isnan(cube).mean()

    if nan_frac > nan_threshold:
        return None

    if nan_frac == 0.0:
        return cube.astype(np.float32)

    filled = cube.copy()

    t_idx, r_idx, c_idx = np.meshgrid(
        np.arange(T), np.arange(P), np.arange(P), indexing='ij'
    )

    for ch in range(C):
        channel = filled[:, :, :, ch]
        nan_mask = np.isnan(channel)

        if not nan_mask.any():
            continue

        valid_mask = ~nan_mask
        t_v = t_idx[valid_mask].astype(np.float32)
        r_v = r_idx[valid_mask].astype(np.float32)
        c_v = c_idx[valid_mask].astype(np.float32)
        val_v = channel[valid_mask]

        if len(val_v) == 0:
            channel[nan_mask] = 0.0
            filled[:, :, :, ch] = channel
            continue

        t_m = t_idx[nan_mask].astype(np.float32)
        r_m = r_idx[nan_mask].astype(np.float32)
        c_m = c_idx[nan_mask].astype(np.float32)

        dt = np.abs(t_m[:, None] - t_v[None, :])
        dr = r_m[:, None] - r_v[None, :]
        dc = c_m[:, None] - c_v[None, :]
        spatial_dist_sq = dr ** 2 + dc ** 2
        temporal_dist_sq = dt ** 2

        combined_dist_sq = alpha * spatial_dist_sq + beta * temporal_dist_sq
        eps = 1e-6
        weights = 1.0 / (combined_dist_sq + eps)

        filled_vals = (weights * val_v[None, :]).sum(axis=1) / weights.sum(axis=1)

        channel[nan_mask] = filled_vals.astype(np.float32)
        filled[:, :, :, ch] = channel

    return filled.astype(np.float32)

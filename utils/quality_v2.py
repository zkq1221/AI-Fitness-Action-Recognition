"""Class-independent visibility-aware policy fixed before classification experiments.

Keep 33 landmarks. Persistent uncertain joints are explicitly neutral-masked,
not presented as measured or reconstructed anatomy. One complete reliable body
side is required to avoid rejecting a valid side view solely for far-side occlusion.
"""
import numpy as np
from scipy.signal import savgol_filter
from utils.core import fill_short_gaps

POLICY = {'version': 'visible_chain_v2', 'visibility_threshold': .5,
          'max_gap_seconds': .12, 'minimum_detected_fraction': .95,
          'minimum_reliable_chain_fraction': .80,
          'left_chain': [11, 13, 15, 23, 25, 27],
          'right_chain': [12, 14, 16, 24, 26, 28],
          'persistent_uncertainty': 'neutral_zero_mask_not_anatomical_imputation',
          'savgol_max_window': 11, 'savgol_polyorder': 3,
          'ground_anchor': False}


def prepare(raw, smooth=False):
    positions = np.asarray(raw['positions'], dtype=np.float64).copy()
    visibility = np.asarray(raw['visibility'])
    image = np.asarray(raw['image_points'])
    fps = float(raw['fps'])
    if positions.shape[1:] != (33, 3) or fps <= 0 or not len(positions):
        raise ValueError('Invalid pose shape, frame count or FPS')
    detected = np.isfinite(positions).all(axis=(1, 2))
    inside = np.isfinite(image).all(axis=2) & ((image >= 0) & (image <= 1)).all(axis=2)
    observed = np.isfinite(positions).all(axis=2) & np.isfinite(visibility) & (visibility >= .5) & inside
    left = observed[:, POLICY['left_chain']].all(axis=1)
    right = observed[:, POLICY['right_chain']].all(axis=1)
    valid = detected & (left | right)
    diagnostic = {'detected_fraction': float(detected.mean()),
                  'reliable_chain_fraction': float(valid.mean()),
                  'left_chain_fraction': float(left.mean()), 'right_chain_fraction': float(right.mean()),
                  'low_confidence_or_outside_fraction': float((~observed).mean())}
    if detected.mean() < .95 or valid.mean() < .80:
        raise ValueError('V2 quality gate failed: ' + str(diagnostic))
    positions[~observed] = np.nan
    positions = fill_short_gaps(positions, max(0, int(round(.12 * fps))))
    usable = np.isfinite(positions).all(axis=2)
    if smooth:
        for joint in range(33):
            indices = np.flatnonzero(usable[:, joint] & valid)
            for run in np.split(indices, np.flatnonzero(np.diff(indices) != 1)+1):
                window = min(11, len(run) if len(run) % 2 else len(run)-1)
                if window > 3:
                    positions[run, joint] = savgol_filter(positions[run, joint], window, 3, axis=0)
    positions[~usable] = 0.
    diagnostic['neutral_mask_fraction_after_short_gaps'] = float((~usable).mean())
    return positions.astype(np.float32), valid, usable, diagnostic

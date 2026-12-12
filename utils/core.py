"""Validated motion preprocessing and video-level dataset boundaries."""
import ast
from utils import runtime
import csv
import hashlib
from pathlib import Path
import numpy as np
from scipy.signal import savgol_filter
from utils.ucf101 import validate_source_groups

ROOT = Path(__file__).resolve().parents[1]
LABELS = {'jumping_jack': 0, 'squat': 1, 'lunge': 2}


def load_npz(path):
    """Materialize arrays and close the archive, including on Windows."""
    with np.load(path, allow_pickle=False) as archive:
        return {name: archive[name] for name in archive.files}


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def read_manifest(path):
    with open(path, encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def validate_manifest(rows, required_splits=('train', 'val')):
    """Reject duplicated originals, unknown provenance, or unreviewed videos."""
    approved = [row for row in rows if row['quality_status'] == 'approved']
    validate_source_groups(approved)
    ids, originals, hashes = set(), set(), set()
    participant_splits = {}
    for row in approved:
        for field in ['video_id', 'original_id', 'source_url', 'author', 'license',
                      'participant_id', 'session_id', 'sha256', 'keypoints_path']:
            if not row.get(field) or row[field].lower() in {'unknown', 'pending'}:
                raise ValueError(f'Missing verified {field}: {row.get("video_id")}')
        if row['class_name'] not in LABELS or int(row['class_id']) != LABELS[row['class_name']]:
            raise ValueError('Class mapping mismatch')
        if row['split'] not in {'train', 'val', 'test'}:
            raise ValueError('Unknown split')
        if row.get('rights_verified') != 'yes' or row.get('full_body_reviewed') != 'yes':
            raise ValueError('Rights and full-video visual review must pass')
        if row['video_id'] in ids or row['original_id'] in originals or row['sha256'] in hashes:
            raise ValueError('Duplicate source/derived clip: originals must stay independent')
        ids.add(row['video_id']); originals.add(row['original_id']); hashes.add(row['sha256'])
        participant = row['participant_id']
        if participant in participant_splits and participant_splits[participant] != row['split']:
            raise ValueError(f'Participant leakage across splits: {participant}')
        participant_splits[participant] = row['split']
    for split in required_splits:
        for name in LABELS:
            if not any(row['split'] == split and row['class_name'] == name for row in approved):
                raise ValueError(f'No approved {split} video for {name}; training is blocked')
    return approved


def fill_short_gaps(points, max_gap=3):
    """Interpolate bounded gaps per joint; never extrapolate or bridge long gaps."""
    result = np.asarray(points, dtype=np.float64).copy()
    for joint in range(33):
        valid = np.isfinite(result[:, joint]).all(axis=1)
        edges = np.flatnonzero(np.diff(np.r_[False, ~valid, False]))
        for start, end in zip(edges[::2], edges[1::2]):
            if start > 0 and end < len(result) and end-start <= max_gap:
                weight = np.arange(1, end-start+1)/(end-start+1)
                result[start:end, joint] = (1-weight[:, None])*result[start-1, joint] + weight[:, None]*result[end, joint]
    return result


def preprocess(points, visibility, fps, smooth=False, visibility_threshold=.5,
               max_gap_seconds=.12, max_invalid_fraction=.10):
    """No foot anchoring. Thresholds are engineering defaults, not tuned results."""
    points = np.asarray(points, dtype=np.float64).copy()
    if points.ndim != 3 or points.shape[1:] != (33, 3) or visibility.shape != points.shape[:2]:
        raise ValueError('Expected positions (frames,33,3) and visibility (frames,33)')
    if not np.isfinite(fps) or fps <= 0 or not len(points):
        raise ValueError('Invalid FPS or empty sequence')
    points[(visibility < visibility_threshold) | ~np.isfinite(visibility)] = np.nan
    points[~np.isfinite(points).all(axis=2)] = np.nan
    max_gap = max(0, int(round(max_gap_seconds*fps)))
    points = fill_short_gaps(points, max_gap)
    valid = np.isfinite(points).all(axis=(1, 2))
    if 1-valid.mean() > max_invalid_fraction:
        raise ValueError('Too many unreliable frames after short-gap interpolation; review/re-film')
    runs = np.split(np.flatnonzero(valid), np.where(np.diff(np.flatnonzero(valid)) != 1)[0]+1)
    if smooth:
        for run in runs:
            window = min(11, len(run) if len(run) % 2 else len(run)-1)
            if window > 3:
                points[run] = savgol_filter(points[run], window, 3, axis=0, mode='interp')
    return points, valid


def windows(points, valid, fps, length=30, target_fps=25):
    """Resample within continuous runs only; fixed duration and no gap bridging."""
    if length < 4 or fps <= 0 or target_fps <= 0:
        raise ValueError('Invalid sequence settings')
    sequences, source_spans = [], []
    indexes = np.flatnonzero(valid)
    for run in np.split(indexes, np.where(np.diff(indexes) != 1)[0]+1):
        if len(run) < 2:
            continue
        source_times = run/fps
        target_times = np.arange(source_times[0], source_times[-1]+1e-9, 1/target_fps)
        flat = points[run].reshape(len(run), 99)
        sampled = np.stack([np.interp(target_times, source_times, flat[:, column]) for column in range(99)], axis=1)
        for start in range(0, len(sampled)-length+1, length//2):
            sequences.append(sampled[start:start+length])
            source_spans.append([float(target_times[start]), float(target_times[start+length-1])])
    if not sequences:
        raise ValueError('No sufficiently long reliable segment')
    return np.asarray(sequences, dtype=np.float32), source_spans


def baseline_class():
    """Compile the unchanged professor ActionMLP class without running its script."""
    import torch.nn as nn
    source = ROOT/'reference/p3_train_mlp.py'
    if not source.exists():
        from utils.models import PortableMLP
        return PortableMLP
    tree = ast.parse(source.read_text(encoding='utf-8-sig'))
    node = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'ActionMLP')
    namespace = {'nn': nn}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(source), 'exec'), namespace)
    return namespace['ActionMLP']

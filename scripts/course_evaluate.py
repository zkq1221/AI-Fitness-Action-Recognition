"""Freeze selection using validation only, then evaluate the held-out groups once."""
import json
import sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.core import ROOT, load_npz, windows, baseline_class, sha256
from utils.quality_v2 import prepare
from utils.ucf101 import validate_source_groups
from p3_train import metrics


def infer_records(checkpoint, records):
    model = baseline_class()(input_size=checkpoint['config']['length']*99, num_classes=3)
    model.load_state_dict(checkpoint['state_dict'])
    model.eval()
    arrays, labels, identifiers = [], [], []
    for row in records:
        path = ROOT/row['keypoints_path']
        if sha256(path) != row['keypoints_sha256']:
            raise ValueError('Changed keypoints')
        raw = load_npz(path)
        points, valid, mask, diagnostic = prepare(raw, checkpoint['config']['smooth'])
        sequence, spans = windows(points, valid, float(raw['fps']), length=checkpoint['config']['length'])
        arrays.append(sequence)
        labels.extend([row['class_id']]*len(sequence))
        identifiers.extend([row['video_id']]*len(sequence))
    features = (np.concatenate(arrays)-checkpoint['mean'].numpy())/checkpoint['scale'].numpy()
    with torch.no_grad():
        probabilities = model(torch.from_numpy(features.astype(np.float32))).softmax(1).numpy()
    return np.asarray(labels), probabilities, np.asarray(identifiers)


def main():
    torch.set_num_threads(2)
    folder = ROOT/'results/course_v2'
    freeze = folder/'final_model.json'
    if freeze.exists():
        raise FileExistsError('Test already unlocked; preserve the original evaluation')
    names = ['E01_baseline', 'E02_balanced', 'E03_balanced_sg']
    reports = [json.loads((folder/name/'validation_metrics.json').read_text()) for name in names]
    winner = max(range(len(names)), key=lambda index: reports[index]['accuracy'])
    checkpoint_path = folder/names[winner]/'best_mlp.pth'
    manifest = ROOT/'data/course_v2/manifest.json'
    records = json.loads(manifest.read_text())['records']
    validate_source_groups(records)
    freeze.write_text(json.dumps({'run': names[winner], 'checkpoint': checkpoint_path.relative_to(ROOT).as_posix(),
        'checkpoint_sha256': sha256(checkpoint_path), 'manifest_sha256': sha256(manifest),
        'selection': 'Maximum validation video accuracy; tie chooses earlier, simpler experiment',
        'validation_accuracies': dict(zip(names, [report['accuracy'] for report in reports])),
        'test_access': 'Selection written before first held-out classification evaluation'}, indent=2))
    checkpoint = torch.load(checkpoint_path, weights_only=True)
    for split in ['train', 'test']:
        labels, probabilities, identifiers = infer_records(checkpoint, [row for row in records if row['split']==split])
        report = metrics(labels, probabilities, identifiers, folder, split)
        print(split, report['accuracy'], report['confusion_matrix'])
    summary = []
    for name, report in zip(names, reports):
        experiment_path = folder/name/'experiment.json'
        experiment = json.loads(experiment_path.read_text())
        experiment['interpretation_next'] = ('Two of three validation videos correct; squat remains confused with lunge. '
            'No demonstrated validation gain from weighting or smoothing. Small validation set limits conclusions. '
            'Freeze the earliest baseline on the accuracy tie; do not tune on held-out outcomes.')
        experiment_path.write_text(json.dumps(experiment, indent=2))
        summary.append({'run': name, 'accuracy': report['accuracy'], 'macro_f1': report['macro avg']['f1-score'],
                        'diagnosis': experiment['diagnosis'], 'change': experiment['change'],
                        'interpretation': experiment['interpretation_next']})
    (folder/'experiment_comparison.json').write_text(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()

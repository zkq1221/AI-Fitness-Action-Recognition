"""Read-only verification of frozen E07 predictions and supplementary test provenance."""
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from utils.core import ROOT, sha256
from course_evaluate import infer_records

torch.set_num_threads(2)
folder = ROOT / 'results/course_v4/final_test_update'
selection = json.loads((ROOT / 'results/course_v4/selection.json').read_text())
assert sha256(ROOT / selection['checkpoint']) == selection['checkpoint_sha256']
development = json.loads((ROOT / 'data/course_v4/development_manifest.json').read_text())
forbidden = {row['source_group'] for row in development['records']} | set(development['excluded_exposed_groups'])
records = json.loads((ROOT / 'data/course_v4/final_test_update/manifest.json').read_text())['records']
assert not ({row['source_group'] for row in records} & forbidden)
assert len(records) == len({row['source_group'] for row in records}) == 3
assert {row['class_id'] for row in records} == {0, 1, 2}
checkpoint = torch.load(ROOT / selection['checkpoint'], weights_only=True)
_, probabilities, identifiers = infer_records(checkpoint, records)
for row in json.loads((folder / 'combined_test_predictions.json').read_text()):
    score = probabilities[identifiers == row['video_id']].mean(0)
    assert int(score.argmax()) == row['predicted']
    np.testing.assert_allclose(score.max(), row['confidence'], rtol=1e-6, atol=1e-7)
    assert row['correct'] == (row['predicted'] == row['true'])
prior = json.loads((ROOT / 'results/course_v4/demo_only_predictions.json').read_text())
current = {row['video_id']: row for row in json.loads((folder / 'demo_only_predictions.json').read_text())}
for row in prior:
    assert current[row['video_id']] == row
assert 'v_JumpingJack_g23_c01' not in current
print(json.dumps({'verified_test_predictions': 3, 'historical_demo_predictions_unchanged': len(prior),
                  'source_group_disjoint': True, 'checkpoint_sha256': sha256(ROOT / selection['checkpoint']),
                  'training_performed': False}))

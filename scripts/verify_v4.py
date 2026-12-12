"""Recompute saved validation and fresh-test predictions without model selection."""
import json
import sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from utils.core import ROOT,load_npz,sha256,baseline_class
from course_evaluate import infer_records
torch.set_num_threads(2)
folder=ROOT/'results/course_v4'
checked=0
for run in ['E06_control','E07_expanded','E08_features']:
    checkpoint=torch.load(folder/run/'best_mlp.pth',weights_only=True)
    payload=load_npz(ROOT/'data/course_v4'/(run+'.npz'))
    assert checkpoint['dataset_sha256']==sha256(ROOT/'data/course_v4'/(run+'.npz'))
    model=baseline_class()(input_size=30*checkpoint['config']['feature_dim'],num_classes=3)
    model.load_state_dict(checkpoint['state_dict']);model.eval()
    with torch.no_grad():probabilities=model(torch.from_numpy(payload['X_val'])).softmax(1).numpy()
    for row in json.loads((folder/run/'validation_predictions.json').read_text()):
        score=probabilities[payload['ids_val']==row['video_id']].mean(0)
        assert int(score.argmax())==row['predicted']
        np.testing.assert_allclose(score.max(),row['confidence'],rtol=1e-6,atol=1e-7)
        checked+=1
development=json.loads((ROOT/'data/course_v4/development_manifest.json').read_text())
fresh=json.loads((ROOT/'data/course_v4/new_test_manifest.json').read_text())['records']
assert not ({row['source_group'] for row in fresh}&({row['source_group'] for row in development['records']}|set(development['excluded_exposed_groups'])))
selection=json.loads((folder/'selection.json').read_text())
assert sha256(ROOT/selection['checkpoint'])==selection['checkpoint_sha256']
checkpoint=torch.load(ROOT/selection['checkpoint'],weights_only=True)
_,probabilities,identifiers=infer_records(checkpoint,fresh)
for row in json.loads((folder/'new_test_predictions.json').read_text()):
    score=probabilities[identifiers==row['video_id']].mean(0)
    assert int(score.argmax())==row['predicted']
    np.testing.assert_allclose(score.max(),row['confidence'],rtol=1e-6,atol=1e-7)
    checked+=1
print(json.dumps({'verified_video_predictions':checked,'group_disjoint':True,'frozen_checkpoint_hash':True}))

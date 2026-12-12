"""Rebuild development tensors without modifying frozen experiments or opening tests."""
import argparse
import json
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from utils.core import ROOT
from experiment_v4 import build

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--run',choices=['E06_control','E07_expanded','E08_features'],default='E07_expanded')
parser.add_argument('--output',type=Path,required=True)
args=parser.parse_args()
if args.output.exists() or args.output.with_suffix('.json').exists():raise FileExistsError(args.output)
records=json.loads((ROOT/'data/course_v4/development_manifest.json').read_text())['records']
config=json.loads((ROOT/'data/course_v4'/(args.run+'.json')).read_text())
payload=build(records,config['feature_mode'],args.run=='E06_control')
args.output.parent.mkdir(parents=True,exist_ok=True)
np.savez_compressed(args.output,**payload)
args.output.with_suffix('.json').write_text(json.dumps(config,indent=2))
print('Rebuilt training and validation only:',args.output)

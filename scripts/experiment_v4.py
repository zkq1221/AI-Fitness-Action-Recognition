"""Controlled data and feature ablations; never open historical or reserved test predictions."""
import argparse
import json
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from utils.core import ROOT,LABELS,load_npz,sha256,windows
from utils.quality_v2 import prepare
from utils.action_features import sample_features,NAMES
from p3_train import train


def build(records,mode,old_train=False):
    payload={}
    feature_arrays={}
    for split in ['train','val']:
        arrays=[]; engineered=[]; labels=[]; identifiers=[]
        for row in records:
            if row['split']!=split or (old_train and split=='train' and row.get('added_v4')):continue
            raw=load_npz(ROOT/row['keypoints_path'])
            points,valid,usable,_=prepare(raw,False)
            sequence,spans=windows(points,valid,float(raw['fps']))
            arrays.append(sequence);engineered.append(sample_features(points,usable,float(raw['fps']),spans))
            labels.extend([row['class_id']]*len(sequence));identifiers.extend([row['video_id']]*len(sequence))
        payload['X_'+split]=np.concatenate(arrays)
        feature_arrays[split]=np.concatenate(engineered)
        payload['y_'+split]=np.asarray(labels,dtype=np.int64);payload['ids_'+split]=np.asarray(identifiers)
    mean=payload['X_train'].mean(axis=(0,1),keepdims=True)
    scale=payload['X_train'].std(axis=(0,1),keepdims=True);scale[scale<1e-6]=1
    for split in ['train','val']:payload['X_'+split]=(payload['X_'+split]-mean)/scale
    feature_mean=np.zeros(10);feature_scale=np.ones(10)
    if mode!='coordinates':
        for column in range(10):
            observed=feature_arrays['train'][:,:,column][feature_arrays['train'][:,:,column+10]>.5]
            if len(observed):
                feature_mean[column]=observed.mean();feature_scale[column]=max(observed.std(),1e-6)
        for split in ['train','val']:
            engineered=feature_arrays[split].copy()
            engineered[:,:,:10]=np.where(engineered[:,:,10:]>.5,(engineered[:,:,:10]-feature_mean)/feature_scale,0)
            payload['X_'+split]=np.concatenate([payload['X_'+split],engineered],axis=2) if mode=='combined' else engineered
    payload.update(mean=mean,scale=scale,feature_mean=feature_mean,feature_scale=feature_scale)
    return payload


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run',required=True,choices=['E06_control','E07_expanded','E08_features','E09_geometry_only']);parser.add_argument('--diagnosis',required=True)
    args=parser.parse_args()
    folder=ROOT/'results/course_v4'
    if (folder/'selection.json').exists():raise ValueError('Frozen; no test-driven tuning')
    records=json.loads((ROOT/'data/course_v4/development_manifest.json').read_text())['records']
    mode='combined' if args.run=='E08_features' else 'geometry' if args.run=='E09_geometry_only' else 'coordinates'
    payload=build(records,mode,args.run=='E06_control')
    destination=ROOT/'data/course_v4'/(args.run+'.npz')
    if destination.exists():raise FileExistsError(destination)
    np.savez_compressed(destination,**payload)
    config={'labels':LABELS,'length':30,'feature_dim':payload['X_train'].shape[-1],'feature_mode':mode,'smooth':False,'class_balanced_loss':False,'feature_names':NAMES,'manifest_sha256':sha256(ROOT/'data/course_v4/development_manifest.json'),'statistics':'training only; geometry moments use observed support only; missing standardized geometry zero with explicit support indicators'}
    config['feature_mean']=payload['feature_mean'].tolist();config['feature_scale']=payload['feature_scale'].tolist()
    destination.with_suffix('.json').write_text(json.dumps(config,indent=2))
    changes={'E06_control':'Original 15 training videos; expanded fixed validation set. Same professor MLP and optimizer.','E07_expanded':'Add quality-approved training source groups; keep E06 validation set and all training settings.','E08_features':'Append 10 geometry/velocity features and 10 support indicators per frame to E07 coordinates. Same hidden layers and training settings; wider input changes parameter count.','E09_geometry_only':'Remove raw XYZ; use 10 geometry/velocity values and 10 support indicators. Same hidden layers and training settings.'}
    train(destination,folder/args.run,diagnosis=args.diagnosis,change=changes[args.run])


if __name__=='__main__':main()

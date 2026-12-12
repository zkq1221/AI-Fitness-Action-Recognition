"""Build immutable train/validation windows; do not open held-out test arrays."""
import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from utils.core import ROOT, LABELS, read_manifest, validate_manifest, preprocess, windows, sha256, load_npz


def build(manifest, output, smooth=False, length=30):
    rows=validate_manifest(read_manifest(manifest))
    if output.exists():
        raise FileExistsError(output)
    arrays={}; sources={}
    for split in ['train','val']:
        samples, labels, ids = [], [], []
        for row in rows:
            if row['split']!=split:
                continue
            raw=load_npz(ROOT/row['keypoints_path'])
            if str(raw['source_sha256'])!=row['sha256']:
                raise ValueError('Video hash does not match keypoint provenance')
            points,valid=preprocess(raw['positions'],raw['visibility'],float(raw['fps']),smooth=smooth)
            sequence,spans=windows(points,valid,float(raw['fps']),length)
            samples.extend(sequence); labels.extend([int(row['class_id'])]*len(sequence))
            ids.extend([row['video_id']]*len(sequence))
            sources[row['video_id']]={'split':split,'keypoints_sha256':sha256(ROOT/row['keypoints_path']),'spans_seconds':spans}
        arrays['X_'+split]=np.asarray(samples,dtype=np.float32)
        arrays['y_'+split]=np.asarray(labels,dtype=np.int64)
        arrays['ids_'+split]=np.asarray(ids)
    # Only training windows determine standardization statistics.
    mean=arrays['X_train'].mean(axis=(0,1),keepdims=True)
    scale=arrays['X_train'].std(axis=(0,1),keepdims=True)
    scale=np.maximum(scale,1e-6)
    for split in ['train','val']:
        arrays['X_'+split]=(arrays['X_'+split]-mean)/scale
    output.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(output,**arrays,mean=mean,scale=scale)
    output.with_suffix('.json').write_text(json.dumps({'manifest_sha256':sha256(manifest),'labels':LABELS,
        'length':length,'target_fps':25,'smooth':smooth,'visibility_threshold':.5,
        'max_gap_seconds':.12,'max_invalid_fraction':.10,'sources':sources},indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',type=Path,default=ROOT/'data/dataset_manifest.csv')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--smooth',action='store_true')
    parser.add_argument('--length',type=int,default=30)
    args=parser.parse_args(); build(args.manifest,args.output,args.smooth,args.length)

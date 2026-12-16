from pathlib import Path
import sys,json,ast
from unittest.mock import patch
import cv2,numpy as np,torch
base=Path(__file__).resolve().parent
sys.path.insert(0,str(base/'scripts'))
from p1_extract import extract
from course_evaluate import infer_records,ROOT,sha256,load_npz,prepare,windows
from utils.quality_v2 import POLICY
torch.set_num_threads(2)
sel=json.loads((ROOT/'results/course_v4/selection.json').read_text())
weight=ROOT/sel['checkpoint']
assert sha256(weight)==sel['checkpoint_sha256']
model=torch.load(weight,weights_only=True,map_location='cpu')
names=['Jumping Jack','Squat','Lunge']
out=base/'poses'
rows=[]
for i,(start,end) in enumerate([(3,11.5),(2,10.5),(1.7,9.5)]):
    key=f'IMG_0{959+i}'
    src=(Path(sys.argv[1]) if len(sys.argv)>1 else base)/f'{key}.mp4'
    path=out/f'{key}.npz'
    if not path.exists():
        if not src.exists(): raise FileNotFoundError('Provide the private recordings directory or restore authorized NPZ files in poses/')
        cap=cv2.VideoCapture(str(src))
        assert cap.get(5)==30 and cap.get(7)>=30*end
        for _ in range(round(start*30)): assert cap.grab()
        class Clip:
            get=cap.get
            release=cap.release
            isOpened=cap.isOpened
            def read(self):
                return cap.read() if cap.get(1)<round(end*30) else (False,None)
        with patch.object(cv2,'VideoCapture',return_value=Clip()):
            extract(src,path)
    raw=load_npz(path)
    if src.exists(): assert str(raw['source_sha256'])==sha256(src)
    n=len(raw['positions'])
    assert n==round((end-start)*30)
    row=dict(video_id=key,class_id=i,truth=names[i],start=start,end=end,frames=n,source_sha256=str(raw['source_sha256']),keypoints_path='poses/'+path.name,keypoints_sha256=sha256(path),predicted=None,confidence=None,correct=False)
    try:
        points,valid,_,diag=prepare(raw,model['config']['smooth'])
    except ValueError as e:
        if not str(e).startswith('V2 quality gate failed'): raise
        diag=ast.literal_eval(str(e).split(': ',1)[1])
        row['failure']=str(e)
    else:
        seq,spans=windows(points,valid,float(raw['fps']),length=model['config']['length'])
        if len(seq):
            _,p,_=infer_records(model,[row])
            score=p.mean(0)
            row.update(predicted=names[score.argmax()],correct=int(score.argmax())==i,confidence=float(score.max()),scores=score.tolist(),windows=len(p),window_scores=p.tolist())
        else: row['failure']='No valid window'
    row.update(diag,valid_frames=round(n*diag['reliable_chain_fraction']))
    rows.append(row)
    print(key,row['predicted'],row['confidence'],diag,flush=True)
assert sha256(weight)==sel['checkpoint_sha256']
report=dict(checkpoint_sha256=sha256(weight),classes=names,policy=POLICY,records=rows,correct=sum(r['correct'] for r in rows),attempted=len(rows),classified=sum(r['predicted'] is not None for r in rows))
report['end_to_end_success']=report['correct']/len(rows)
report['classified_accuracy']=report['correct']/report['classified'] if report['classified'] else None
target=base/'self_test.json'
if target.exists():
    old=json.loads(target.read_text())
    for a,b in zip(old['records'],rows):
        assert a['keypoints_sha256']==b['keypoints_sha256'] and a['predicted']==b['predicted']
        np.testing.assert_allclose(a.get('window_scores',[]),b.get('window_scores',[]),rtol=1e-6,atol=1e-7)
    print('Verified')
else: target.write_text(json.dumps(report,indent=2))

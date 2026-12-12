"""Render genuine frozen clip predictions, without duplicating independent sources."""
import json
import argparse
import subprocess
import sys
from pathlib import Path
import cv2
import imageio_ffmpeg
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from utils.core import ROOT, sha256, load_npz
from course_visuals import EDGES, write_image


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT.parent/'Final_Submission/course_v4/student_Final_Project_Demo.mp4')
    parser.add_argument('--workspace',type=Path,default=ROOT.parent)
    parser.add_argument('--results',type=Path,default=ROOT/'results/course_v4')
    parser.add_argument('--test-manifest',type=Path,default=ROOT/'data/course_v4/new_test_manifest.json')
    args=parser.parse_args()
    historical=ROOT/'results/course_v2'
    results=args.results
    (results/'figures').mkdir(parents=True,exist_ok=True)
    freeze=json.loads((ROOT/'results/course_v4/selection.json').read_text())
    if sha256(ROOT/freeze['checkpoint'])!=freeze['checkpoint_sha256']:
        raise ValueError('Frozen checkpoint changed')
    all_rows=json.loads((results/'demo_manifest.json').read_text())
    fresh=json.loads(args.test_manifest.read_text())['records']
    fresh_ids={row['video_id'] for row in fresh}
    rows={row['video_id']:row for row in all_rows}
    predictions=json.loads((results/'demo_only_predictions.json').read_text())
    predictions.sort(key=lambda row:(row['true'],row['video_id']))
    if {row['true'] for row in predictions}!={0,1,2} or not any(not row['correct'] for row in predictions):
        raise ValueError('Need all classes and a genuine failure')
    output=args.output
    if output.exists(): raise FileExistsError(output)
    temporary=ROOT.parent/'cache/report_build_v4_final/demo_intermediate.mp4'
    temporary.parent.mkdir(parents=True,exist_ok=True)
    writer=cv2.VideoWriter(str(temporary),cv2.VideoWriter_fourcc(*'mp4v'),25,(1280,720))
    if not writer.isOpened(): raise RuntimeError('Video writer unavailable')
    names=['Jumping Jack','Squat','Lunge']
    timeline=[]; written=0
    for prediction in predictions:
        row=rows[prediction['video_id']]
        if row['split']!='test': raise ValueError('Non-held-out source')
        video=args.workspace/row['video_relative_to_workspace']
        if sha256(video)!=row['video_sha256']: raise ValueError('Changed video')
        raw=load_npz(ROOT/row['keypoints_path'])
        capture=cv2.VideoCapture(str(video)); frames=[]
        while True:
            ok,frame=capture.read()
            if not ok: break
            frames.append(frame)
        capture.release()
        if len(frames)!=len(raw['positions']): raise ValueError('Frame count mismatch')
        fps=float(raw['fps']); start=written/25
        for index in range(round(len(frames)/fps*25)):
            source_index=min(int(index/25*fps),len(frames)-1)
            frame=frames[source_index].copy()
            pixels=raw['image_points'][source_index]*np.array([frame.shape[1],frame.shape[0]])
            visible=(raw['visibility'][source_index]>=.5)&np.isfinite(pixels).all(axis=1)
            for first,second in EDGES:
                if visible[first] and visible[second]:
                    cv2.line(frame,tuple(pixels[first].astype(int)),tuple(pixels[second].astype(int)),(30,220,40),1)
            canvas=np.full((720,1280,3),(22,28,35),dtype=np.uint8)
            scale=min(1200/frame.shape[1],500/frame.shape[0])
            resized=cv2.resize(frame,(round(frame.shape[1]*scale),round(frame.shape[0]*scale)))
            left=(1280-resized.shape[1])//2
            canvas[155:155+resized.shape[0],left:left+resized.shape[1]]=resized
            color=(80,220,100) if prediction['correct'] else (80,90,250)
            lines=[f"Truth: {names[prediction['true']]}    Prediction: {names[prediction['predicted']]}",
                   f"{'CORRECT' if prediction['correct'] else 'ERROR'}    Mean softmax: {prediction['confidence']:.1%} (uncalibrated)",
                   row['video_id']+'    '+('Frozen E07 held-out group' if row['video_id'] in fresh_ids else 'Historical exposed group (demo only)')]
            for line_index,line in enumerate(lines):
                cv2.putText(canvas,line,(40,35+line_index*44),cv2.FONT_HERSHEY_SIMPLEX,.78,color if line_index==1 else (235,235,235),2)
            cv2.putText(canvas,'Offline whole-clip prediction | Original speed | UCF101 / Soomro et al., 2012',(35,687),cv2.FONT_HERSHEY_SIMPLEX,.65,(225,225,225),1)
            cv2.putText(canvas,'Local academic review only. Public media redistribution permission unconfirmed.',(35,710),cv2.FONT_HERSHEY_SIMPLEX,.52,(180,190,205),1)
            writer.write(canvas); written+=1
            if index==round(len(frames)/fps*25)//2:
                write_image(results/'figures'/(row['video_id']+'_demo.png'),canvas)
        timeline.append({'video_id':row['video_id'],'start_seconds':start,'end_seconds':written/25,
                         'source_group':row['source_group'],**prediction})
    writer.release()
    if not 60<=written/25<=180: raise ValueError(f'Demo duration {written/25} outside requirement')
    output.parent.mkdir(parents=True,exist_ok=True)
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),'-nostdin','-n','-i',str(temporary),'-c:v','libx264',
                    '-crf','18','-preset','medium','-pix_fmt','yuv420p','-movflags','+faststart',str(output)],check=True)
    capture=cv2.VideoCapture(str(output)); decoded=0
    while capture.read()[0]: decoded+=1
    capture.release()
    if decoded!=written: raise ValueError('Output decode count mismatch')
    (results/'demo_provenance.json').write_text(json.dumps({'duration_seconds':written/25,'decoded_frames':decoded,
        'source_groups':len({row['source_group'] for row in timeline}),'clips':len(timeline),'timeline':timeline,
        'checkpoint_sha256':freeze['checkpoint_sha256'],'sha256':sha256(output),
        'disclosure':f'{len(timeline)} clips from {len({row["source_group"] for row in timeline})} groups. {len(fresh_ids)} frozen-model held-out clips; the remaining clips are historical exposed demonstrations. Sequential test additions are not a wholly new cohort. Never pool historical demo outcomes with test metrics.'},indent=2))
    print('Verified demo:',written/25,'seconds',decoded,'decoded frames')


if __name__=='__main__': main()

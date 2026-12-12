"""Create source-linked examples and failure plots from the frozen real experiment."""
import json
import sys
from pathlib import Path
import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import mediapipe as mp
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from utils.core import ROOT, load_npz
from utils.quality_v2 import prepare

EDGES = list(mp.solutions.pose.POSE_CONNECTIONS)


def write_image(path, image):
    cv2.imencode('.png',image)[1].tofile(str(path))


def main():
    folder = ROOT/'results/course_v2/figures'
    folder.mkdir(parents=True,exist_ok=True)
    records = json.loads((ROOT/'data/course_v2/manifest.json').read_text())['records']
    predictions = {row['video_id']:row for row in json.loads((folder.parent/'test_predictions.json').read_text())}
    selected = [row for row in records if row['split']=='test']
    statistics=[]
    for row in selected:
        name = row['video_id']
        raw=load_npz(ROOT/row['keypoints_path'])
        points,valid,mask,diagnostic=prepare(raw)
        filtered,_,_,_=prepare(raw,smooth=True)
        frame_index=int(np.flatnonzero(valid)[len(np.flatnonzero(valid))//2])
        capture=cv2.VideoCapture(str(ROOT.parent/row['video_relative_to_workspace']))
        capture.set(cv2.CAP_PROP_POS_FRAMES,frame_index)
        ok,frame=capture.read(); capture.release()
        if not ok: raise ValueError('Cannot read example frame')
        write_image(folder/(name+'_frame.png'),frame)
        overlay=frame.copy()
        reliable=raw['visibility'][frame_index]>=.5
        pixels=raw['image_points'][frame_index]*np.array([frame.shape[1],frame.shape[0]])
        for first,second in EDGES:
            if reliable[first] and reliable[second] and np.isfinite(pixels[[first,second]]).all():
                cv2.line(overlay,tuple(pixels[first].astype(int)),tuple(pixels[second].astype(int)),(30,220,40),1)
        write_image(folder/(name+'_pose.png'),overlay)
        figure=plt.figure(figsize=(10,4.5))
        for column,(title,values) in enumerate([('Raw reliable landmarks',points),('Savitzky-Golay',filtered)],1):
            axis=figure.add_subplot(1,2,column,projection='3d')
            for first,second in EDGES:
                if mask[frame_index,first] and mask[frame_index,second]:
                    pair=values[frame_index,[first,second]]
                    axis.plot(pair[:,0],pair[:,2],pair[:,1],color='#006cb8')
            axis.set(xlim=(-1,1),ylim=(-1,1),zlim=(-1,1),xlabel='X (m, estimated)',ylabel='Z (m)',zlabel='Y up (m)',title=title)
            axis.set_box_aspect((1,1,1))
        figure.suptitle(name+' | hip-relative coordinates; unobserved joints omitted',fontsize=10)
        figure.tight_layout(); figure.savefig(folder/(name+'_3d.png'),dpi=180); plt.close(figure)
        figure,axes=plt.subplots(1,2,figsize=(10,3.8))
        time=np.arange(len(points))/float(raw['fps'])
        for joint,label in [(25,'Left knee'),(26,'Right knee')]:
            visible=mask[:,joint]&valid
            original=points[:,joint,1].copy(); original[~visible]=np.nan
            smooth=filtered[:,joint,1].copy(); smooth[~visible]=np.nan
            axes[0].plot(time,original,label=label+' raw',alpha=.6)
            axes[0].plot(time,smooth,'--',label=label+' SG')
        axes[0].set(xlabel='Time (s)',ylabel='Hip-relative Y (m)',title='Knee motion'); axes[0].legend(fontsize=7)
        axes[1].plot(time,raw['visibility'][:,25],label='Left knee visibility')
        axes[1].plot(time,raw['visibility'][:,26],label='Right knee visibility')
        axes[1].axhline(.5,color='gray',linestyle='--'); axes[1].set(xlabel='Time (s)',ylim=(0,1.05),title='Confidence proxy'); axes[1].legend(fontsize=7)
        figure.tight_layout(); figure.savefig(folder/(name+'_curves.png'),dpi=180); plt.close(figure)
        statistics.append({'video_id':name,'frame_index':frame_index,**diagnostic,**predictions[name]})
    (folder/'examples.json').write_text(json.dumps(statistics,indent=2))
    print('Saved real frames, pose overlays, 3D plots and curves:',len(selected))


if __name__=='__main__': main()

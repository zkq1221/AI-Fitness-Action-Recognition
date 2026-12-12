"""BlazePose extraction reused from Assignment 3; preserve every source frame."""
import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2
import mediapipe as mp
import numpy as np
from utils.core import sha256


def extract(video, output):
    if output.exists():
        raise FileExistsError(output)
    capture = cv2.VideoCapture(str(video))
    fps = capture.get(cv2.CAP_PROP_FPS)
    if not capture.isOpened() or fps <= 0:
        raise ValueError('Cannot decode video or determine FPS')
    positions, visibility, image_points = [], [], []
    # Same BlazePose heavy-model settings and Y conversion as Assignment 3.
    with mp.solutions.pose.Pose(model_complexity=2, smooth_landmarks=True,
            min_detection_confidence=.5, min_tracking_confidence=.5) as pose:
        while True:
            ok, image = capture.read()
            if not ok:
                break
            result = pose.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            if result.pose_world_landmarks and result.pose_landmarks:
                positions.append([[point.x, -point.y, point.z] for point in result.pose_world_landmarks.landmark])
                visibility.append([point.visibility for point in result.pose_world_landmarks.landmark])
                image_points.append([[point.x,point.y] for point in result.pose_landmarks.landmark])
            else:
                positions.append(np.full((33,3),np.nan))
                visibility.append(np.zeros(33))
                image_points.append(np.full((33,2),np.nan))
    capture.release()
    if not positions:
        raise ValueError('Empty video')
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, positions=np.asarray(positions,dtype=np.float32),
        visibility=np.asarray(visibility,dtype=np.float32), image_points=np.asarray(image_points,dtype=np.float32),
        frames=np.arange(len(positions)), timestamps=np.arange(len(positions))/fps, fps=fps,
        source_sha256=sha256(video))
    output.with_suffix('.json').write_text(json.dumps({'decoded_frames':len(positions),'fps':fps,
        'coordinate_system':'MediaPipe hip-relative estimated metres; Y inverted; not absolute jump height',
        'source_sha256':sha256(video),'model':'MediaPipe Pose heavy, model_complexity=2'},indent=2))


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--video',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    extract(args.video,args.output)

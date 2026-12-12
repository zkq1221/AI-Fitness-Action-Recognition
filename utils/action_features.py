"""Visibility-aware action geometry; missing features never masquerade as measured angles."""
import numpy as np

NAMES=['left_knee_rad','right_knee_rad','knee_asymmetry_rad','ankle_distance_torso','ankle_height_difference_torso','left_arm_rad','right_arm_rad','left_hip_rad','right_hip_rad','mean_joint_speed_torso_per_second']


def geometry(points,usable,fps):
    points=np.asarray(points,dtype=np.float64)
    usable=np.asarray(usable,dtype=bool)
    values=[];validity=[]
    def angle(first,center,last):
        first_vector=points[:,first]-points[:,center]
        last_vector=points[:,last]-points[:,center]
        denominator=np.linalg.norm(first_vector,axis=1)*np.linalg.norm(last_vector,axis=1)
        valid=usable[:,[first,center,last]].all(axis=1)&(denominator>1e-8)
        cosine=np.sum(first_vector*last_vector,axis=1)/np.maximum(denominator,1e-8)
        return np.arccos(np.clip(cosine,-1,1)),valid
    def append(value,valid):
        values.append(np.where(valid,value,0));validity.append(valid)
    left,left_valid=angle(23,25,27);right,right_valid=angle(24,26,28)
    append(left,left_valid);append(right,right_valid)
    append(np.abs(left-right),left_valid&right_valid)
    lengths=np.stack([np.linalg.norm(points[:,11]-points[:,23],axis=1),np.linalg.norm(points[:,12]-points[:,24],axis=1)],axis=1)
    length_valid=np.stack([usable[:,11]&usable[:,23],usable[:,12]&usable[:,24]],axis=1)&(lengths>.05)
    scale=(lengths*length_valid).sum(axis=1)/np.maximum(length_valid.sum(axis=1),1)
    scale_valid=length_valid.any(axis=1);scale=np.maximum(scale,.05)
    feet_valid=usable[:,27]&usable[:,28]&scale_valid
    append(np.linalg.norm(points[:,27]-points[:,28],axis=1)/scale,feet_valid)
    append(np.abs(points[:,27,1]-points[:,28,1])/scale,feet_valid)
    for triple in [(13,11,23),(14,12,24),(11,23,25),(12,24,26)]:append(*angle(*triple))
    joints=[13,14,15,16,25,26,27,28]
    speed=np.zeros(len(points));speed_valid=np.zeros(len(points),dtype=bool)
    pair_valid=usable[1:,joints]&usable[:-1,joints]
    distance=np.linalg.norm(np.diff(points[:,joints],axis=0),axis=2)*fps
    speed[1:]=(distance*pair_valid).sum(axis=1)/np.maximum(pair_valid.sum(axis=1),1)/scale[1:]
    speed_valid[1:]=(pair_valid.sum(axis=1)>=2)&scale_valid[1:]&scale_valid[:-1]
    append(speed,speed_valid)
    return np.stack(values,axis=1).astype(np.float32),np.stack(validity,axis=1)


def sample_features(points,usable,fps,spans,length=30):
    values,valid=geometry(points,usable,fps)
    source=np.arange(len(points))/fps
    output=[]
    for start,end in spans:
        times=start+np.arange(length)/25
        sampled=np.stack([np.interp(times,source,values[:,column]) for column in range(len(NAMES))],axis=1)
        support=np.stack([np.interp(times,source,valid[:,column].astype(float))>=1-1e-7 for column in range(len(NAMES))],axis=1)
        output.append(np.concatenate([np.where(support,sampled,0),support.astype(float)],axis=1))
    return np.asarray(output,dtype=np.float32)

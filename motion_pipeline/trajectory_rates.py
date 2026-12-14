"""Three-point position acceleration and interval SO(3) angular differences.

Taking two central first differences hides an alternating-frame displacement.
This policy uses adjacent samples for acceleration; endpoint acceleration uses
the nearest complete stencil. Units are seconds, metres and radians.
"""
import numpy as np
from scipy.spatial.transform import Rotation


def second_difference(values, dt):
    interior=np.diff(values,n=2,axis=0)/dt**2
    return np.concatenate([interior[:1],interior,interior[-1:]],axis=0)


def generalized_rates(q, dt):
    if len(q)<3 or not np.isfinite(dt) or dt<=0:raise ValueError('Need three samples and positive dt')
    r=Rotation.from_quat(q[:,3:7],scalar_first=True)
    intervals=(r[1:]*r[:-1].inv()).as_rotvec()/dt
    w=np.vstack([intervals[0],(intervals[:-1]+intervals[1:])/2,intervals[-1]])
    alpha=np.vstack([np.diff(intervals,axis=0)[:1],np.diff(intervals,axis=0),np.diff(intervals,axis=0)[-1:]])/dt
    v=np.c_[np.gradient(q[:,:3],dt,axis=0),r.inv().apply(w),np.gradient(q[:,7:],dt,axis=0)]
    a=np.c_[second_difference(q[:,:3],dt),r.inv().apply(alpha),second_difference(q[:,7:],dt)]
    return v,a

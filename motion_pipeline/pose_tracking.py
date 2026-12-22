"""Per-frame mapped body pose residuals for independent temporal adaptation."""
import mujoco
import numpy as np
from scipy import sparse
from scipy.spatial.transform import Rotation
from .trajectory_coordinates import right_jacobian


def pose_tracking(model, coordinates, x, tasks, position_cost, rotation_cost, jacobian):
    data = mujoco.MjData(model)
    n, dim = x.shape
    residual, rows, cols, values = [], [], [], []
    jp, jr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
    for i in range(n):
        data.qpos[:] = coordinates.pose(i, x[i])
        mujoco.mj_forward(model, data)
        transform = coordinates.velocity_map(i, x[i]) if jacobian else None
        for body, positions, rotations, has_position, has_rotation in tasks:
            if jacobian:
                mujoco.mj_jacBody(model, data, jp, jr, body)
            blocks = []
            if has_position and position_cost:
                weight = np.sqrt(position_cost)
                blocks.append((weight*(data.xpos[body]-positions[i]), weight*jp@transform if jacobian else None))
            if has_rotation and rotation_cost:
                error = (rotations[i].inv()*Rotation.from_quat(data.xquat[body], scalar_first=True)).as_rotvec()
                weight = np.sqrt(rotation_cost)
                derivative = weight*np.linalg.solve(right_jacobian(-error), rotations[i].as_matrix().T@jr@transform) if jacobian else None
                blocks.append((weight*error, derivative))
            for value, derivative in blocks:
                offset = len(residual)
                residual.extend(value.tolist())
                if jacobian:
                    r, c = np.nonzero(abs(derivative)>1e-12)
                    rows.extend((offset+r).tolist())
                    cols.extend((i*dim+c).tolist())
                    values.extend(derivative[r,c].tolist())
    return np.array(residual), sparse.csc_matrix((values,(rows,cols)),shape=(len(residual),x.size)) if jacobian else None


def point_tracking(model, coordinates, x, tasks, cost, jacobian):
    """Track explicit body material points, rather than joint/body origins."""
    data=mujoco.MjData(model);n,dim=x.shape
    residual=[];rows=[];cols=[];values=[];jp=np.zeros((3,model.nv))
    for i,body,local,target,confidence in tasks:
        data.qpos[:]=coordinates.pose(i,x[i]);mujoco.mj_forward(model,data)
        point=data.xpos[body]+data.xmat[body].reshape(3,3)@local
        weight=np.sqrt(cost*confidence);offset=len(residual)
        residual.extend((weight*(point-target)).tolist())
        if jacobian:
            mujoco.mj_jac(model,data,jp,None,point,body)
            derivative=weight*jp@coordinates.velocity_map(i,x[i]);r,c=np.nonzero(abs(derivative)>1e-12)
            rows.extend((offset+r).tolist());cols.extend((i*dim+c).tolist());values.extend(derivative[r,c].tolist())
    return np.array(residual),sparse.csc_matrix((values,(rows,cols)),shape=(len(residual),x.size)) if jacobian else None

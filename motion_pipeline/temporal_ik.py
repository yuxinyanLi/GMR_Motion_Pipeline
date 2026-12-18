"""Sparse, bounded Gauss-Newton trajectory IK for scalar hinge coordinates.

Multiple output frames are solved jointly, using real output dt for scalar
coordinate derivatives. Free-base parameters, if any, are supplied by the caller.
Relative rotation-offset derivatives are not actual base angular rates.
"""
from dataclasses import dataclass
import numpy as np
from scipy import sparse
import osqp


@dataclass
class TemporalSettings:
    dt: float = 1/60
    velocity_budget: float = 9.
    acceleration_budget: float = 150.
    velocity_cost: float = .002
    acceleration_cost: float = .000002
    reference_cost: float = .01
    trust_radius: float = .25
    damping: float = .1
    iterations: int = 25
    end_stationary: bool = False
    free_start: bool = False
    free_end: bool = False
    qp_max_iter: int = 15000
    qp_eps: float = 1e-6
    geometry_tolerance_m: float = 1e-5
    qp_objective_scale: float = 1.
    line_search_alphas: tuple = (1., .5, .25, .125, .0625, .03125)


def derivative_operators(n,dimension,dt):
    one=sparse.diags([-np.ones(n-1),np.ones(n-1)],[0,1],shape=(n-1,n),format='csc')
    two=sparse.diags([np.ones(n-2),-2*np.ones(n-2),np.ones(n-2)],[0,1,2],shape=(n-2,n),format='csc')
    return sparse.kron(one,sparse.eye(dimension),format='csc')/dt,sparse.kron(two,sparse.eye(dimension),format='csc')/dt**2


def solve_hinge_trajectory(initial,lower,upper,evaluate,settings,progress=None,checkpoint=None):
    """evaluate(x,jacobian) returns residual, sparse Jacobian, G, h, metadata.

    G dx <= h are local geometry constraints. First/last two frames stay fixed.
    Position, velocity and acceleration bounds apply to the resulting trajectory,
    not independently to each inner IK step. Coordinates are unwrapped hinges.
    """
    x=initial.copy();n,d=x.shape;size=x.size;reference=x.ravel().copy()
    D1,D2=derivative_operators(n,d,settings.dt);I=sparse.eye(size,format='csc')
    ref_weights=np.tile(np.broadcast_to(settings.reference_cost,(d,)),n)
    temporal=settings.velocity_cost*(D1.T@D1)+settings.acceleration_cost*(D2.T@D2)+sparse.diags(ref_weights,format='csc')
    vbounds=np.tile(np.broadcast_to(settings.velocity_budget,(d,)),n-1)
    abounds=np.tile(np.broadcast_to(settings.acceleration_budget,(d,)),n-2)
    lo=np.broadcast_to(lower,(n,d)).ravel().copy();hi=np.broadcast_to(upper,(n,d)).ravel().copy()
    fixed=np.array([],dtype=int) if settings.free_start else np.arange(2*d)
    if not settings.end_stationary and not settings.free_end:fixed=np.r_[fixed,np.arange((n-2)*d,n*d)]
    log=[]
    def objective(z,residual):
        v=D1@z;a=D2@z;delta=z-reference
        return float(residual@residual+settings.velocity_cost*(v@v)+settings.acceleration_cost*(a@a)+np.dot(ref_weights,delta**2))
    def infeasibility(z,G=None,h=None):
        violations=[np.maximum(lo-z,0),np.maximum(z-hi,0),np.maximum(np.abs(D1@z)-vbounds,0)*settings.dt,
            np.maximum(np.abs(D2@z)-abounds,0)*settings.dt**2]
        return float(sum(v@v for v in violations))
    for it in range(settings.iterations):
        r,J,G,h,meta=evaluate(x,True);z=x.ravel();v=D1@z;a=D2@z
        P=(J.T@J)+temporal+settings.damping*I;gradient=J.T@r+temporal@z-ref_weights*reference
        boxlo=np.maximum(lo-z,-settings.trust_radius);boxhi=np.minimum(hi-z,settings.trust_radius)
        boxlo[fixed]=0;boxhi[fixed]=0
        # The seed violates the final rate budgets. Restore feasibility gradually:
        # one bounded nonlinear step need not repair the entire trajectory at once.
        vfactor=max(1.,.85*float(np.max(np.abs(v)/vbounds)))
        afactor=max(1.,.85*float(np.max(np.abs(a)/abounds)))
        vbudget=vbounds*vfactor;abudget=abounds*afactor
        A=sparse.vstack([I,D1*settings.dt,D2*settings.dt**2,G],format='csc')
        l=np.r_[boxlo,(-vbudget-v)*settings.dt,(-abudget-a)*settings.dt**2,np.full(G.shape[0],-np.inf)]
        u=np.r_[boxhi,(vbudget-v)*settings.dt,(abudget-a)*settings.dt**2,h]
        if settings.end_stationary:
            l[size+(n-2)*d:size+(n-1)*d]=-v[-d:]*settings.dt
            u[size+(n-2)*d:size+(n-1)*d]=-v[-d:]*settings.dt
        solver=osqp.OSQP();solver.setup(P=sparse.triu(P*settings.qp_objective_scale,format='csc'),q=np.asarray(gradient)*settings.qp_objective_scale,A=A,l=l,u=u,
            verbose=False,eps_abs=settings.qp_eps,eps_rel=settings.qp_eps,max_iter=settings.qp_max_iter,polishing=True)
        answer=solver.solve()
        if answer.info.status_val not in (1,2):
            entry={'iteration':it,'qp_status':answer.info.status,'accepted':False,'osqp_iterations':int(answer.info.iter),'primal_residual':float(answer.info.prim_res),'dual_residual':float(answer.info.dual_res)}
            log.append(entry)
            if progress:progress(entry)
            break
        dx=answer.x.copy();dx[fixed]=0.
        oldobj=objective(z,r);oldmerit=oldobj+1e7*(infeasibility(z)+meta.get('geometry_violation_squared',0.)+meta.get('collision_violation_squared',0.))+1e6*meta.get('centroidal_force_violation_l1_scaled',0.)
        accepted=False;first_rejection=None
        for alpha in settings.line_search_alphas:
            candidate=(z+alpha*dx).reshape(n,d)
            cr,_,_,_,cm=evaluate(candidate,False)
            merit=objective(candidate.ravel(),cr)+1e7*(infeasibility(candidate.ravel())+cm.get('geometry_violation_squared',0.)+cm.get('collision_violation_squared',0.))+1e6*cm.get('centroidal_force_violation_l1_scaled',0.)
            # Exact geometry is checked after nonlinear FK, not only via G dx.
            floor_threshold=min(-settings.geometry_tolerance_m,meta['min_variable_mesh_clearance_m']+1e-6)
            collision_threshold=min(-settings.geometry_tolerance_m,meta.get('minimum_self_distance_m',np.inf)+1e-6)
            force_threshold=max(1e-3,meta.get('centroidal_force_constraint_violation_max',0.)-1e-6)
            support_threshold=max(meta.get('support_height_limit_m',np.inf)+settings.geometry_tolerance_m,meta.get('max_support_height_m',0.)-1e-6)
            if merit<=oldmerit+1e-7 and cm.get('quality_guard_ok',True) and cm['min_variable_mesh_clearance_m']>=floor_threshold and cm.get('minimum_self_distance_m',np.inf)>=collision_threshold and cm.get('centroidal_force_constraint_violation_max',0.)<=force_threshold and cm.get('max_support_height_m',0.)<=support_threshold:
                x=candidate;accepted=True;break
            if first_rejection is None:
                first_rejection={'alpha':alpha,'merit_before':oldmerit,'merit_candidate':merit,
                    'failed_checks':[name for name,ok in [('merit',merit<=oldmerit+1e-7),('quality_guard',cm.get('quality_guard_ok',True)),
                        ('floor',cm['min_variable_mesh_clearance_m']>=floor_threshold),('self_collision',cm.get('minimum_self_distance_m',np.inf)>=collision_threshold),
                        ('force_constraint',cm.get('centroidal_force_constraint_violation_max',0.)<=force_threshold),('support_height',cm.get('max_support_height_m',0.)<=support_threshold)] if not ok],
                    'floor_m':cm['min_variable_mesh_clearance_m'],'self_distance_m':cm.get('minimum_self_distance_m'),
                    'fidelity':cm.get('fidelity'),'force_peaks':{k:v for k,v in cm.get('force_fit',{}).items() if k in ['maximum_residual_component','maximum_root_force_residual_over_bw','unweighted_norm_max']}}
        entry={'iteration':it,'objective_before':oldobj,'objective_after':objective(x.ravel(),cr) if accepted else oldobj,
            'restoration_velocity_factor':vfactor,'restoration_acceleration_factor':afactor,
            'qp_status':answer.info.status,'alpha':alpha if accepted else 0.,'accepted':accepted,
            'max_increment_rad':float(np.abs(alpha*dx).max()) if accepted else 0.,
            'velocity_max_rad_s':float(np.abs(D1@x.ravel()).max()),'acceleration_max_rad_s2':float(np.abs(D2@x.ravel()).max()),
            'min_mesh_clearance_m':cm['min_variable_mesh_clearance_m'] if accepted else meta['min_variable_mesh_clearance_m']}
        if 'minimum_self_distance_m' in meta:entry['minimum_self_distance_m']=cm['minimum_self_distance_m'] if accepted else meta['minimum_self_distance_m']
        for key in ['max_support_height_m','max_coupled_tendon_violation','centroidal_force_constraint_violation_max','minimum_normal_force_over_bw','flight_force_residual_max_over_bw']:
            if key in meta:entry[key]=cm[key] if accepted else meta[key]
        log.append(entry)
        if first_rejection is not None:entry['first_rejected_trial']=first_rejection
        if progress:progress(entry)
        if checkpoint and accepted:checkpoint(x,log)
        if not accepted or np.abs(alpha*dx).max()<1e-5:break
        if len(log)>=8 and vfactor<=1.00001 and afactor<=1.00001 and cm['min_variable_mesh_clearance_m']>=-1e-5 and cm.get('minimum_self_distance_m',np.inf)>=-1e-5 and cm.get('centroidal_force_constraint_violation_max',0.)<=1e-3:
            recent=log[-5:]
            if all(h['accepted'] and h['max_increment_rad']<.005 and abs(h['objective_after']-h['objective_before'])<1e-6*max(1.,h['objective_before']) for h in recent):
                entry['stop_reason']='Small numerical progress over five accepted iterations; not a global optimum certificate';break
    return x,log

"""Evaluate four pose profiles at 1 ms; export metrics, traces and figures."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from model import DEFAULT_URDF, HOME, PinocchioBackend, NumpyBackend, log_rotation
from controller import TaskSpacePID, step_world
from profiles import NAMES, DT, MOVE_TIME, HOLD_TIME, desired_pose


def evaluate(backend,name):
    q=HOME.copy(); v=np.zeros(7)
    p0,R0,_,_=backend.kinematics(q)
    controller=TaskSpacePID(backend,q)
    times=np.arange(round((MOVE_TIME+HOLD_TIME)/DT)+1)*DT
    positions=[]; targets=[]; errors=[]; joint_states=[]; velocities=[]; torques=[]; sat=[]; skeletons=[]
    for i,t in enumerate(times):
        kin=backend.kinematics(q); p,R,_,points=kin
        pd,Rd,twist=desired_pose(name,t,p0,R0)
        tau,e,saturated=controller.command(q,v,pd,Rd,twist,DT,kin)
        positions.append(p.copy()); targets.append(pd); errors.append(e); joint_states.append(q.copy()); velocities.append(v.copy()); torques.append(tau); sat.append(saturated.any())
        if i in (0,round(MOVE_TIME/DT),len(times)-1): skeletons.append(points.copy())
        if i<len(times)-1: q,v=step_world(backend,q,v,tau,DT)
    p,pd,e,q,v,tau=[np.array(x) for x in (positions,targets,errors,joint_states,velocities,torques)]
    poserr=np.linalg.norm(e[:,:3],axis=1); roterr=np.linalg.norm(e[:,3:],axis=1)
    if not np.all(np.isfinite(np.c_[p,pd,e,q,v,tau])): raise FloatingPointError('Non-finite trace')
    limits_ok=bool(np.all(q>=backend.lower-1e-10) and np.all(q<=backend.upper+1e-10) and np.all(abs(v)<=backend.velocity+1e-10) and np.all(abs(tau)<=backend.effort+1e-10))
    if not limits_ok: raise RuntimeError('Joint limits violated')
    metrics={'profile':name,'samples':len(times),'position_rmse_mm':float(1000*np.sqrt(np.mean(poserr**2))), 'orientation_rmse_deg':float(np.degrees(np.sqrt(np.mean(roterr**2)))), 'final_position_error_mm':float(1000*poserr[-1]),'final_orientation_error_deg':float(np.degrees(roterr[-1])), 'saturation_percent':float(100*np.mean(sat)), 'limits_ok':limits_ok}
    return dict(t=times,p=p,pd=pd,e=e,q=q,v=v,tau=tau,sat=np.array(sat),skeletons=np.array(skeletons),metrics=metrics)


def save_trace(result,out,name):
    labels=['time_s']+[f'{prefix}_{axis}' for prefix in ('actual_m','desired_m','position_error_m','orientation_error_rad') for axis in 'xyz']+[f'{prefix}{i}' for prefix in ('q_rad_','v_rad_s_','torque_Nm_') for i in range(1,8)]+['saturated']
    # Record every 10th state for compact, reproducible repository plots.
    a=np.c_[result['t'],result['p'],result['pd'],result['e'],result['q'],result['v'],result['tau'],result['sat']][::10]
    np.savetxt(out/f'{name}.csv',a,delimiter=',',header=','.join(labels),comments='',fmt='%.8g')


def plot_results(results,out,backend_name):
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':130})
    fig=plt.figure(figsize=(11,9.5)); fig.suptitle(f'End-effector paths | {backend_name} backend',fontweight='bold',fontsize=15, y=.98)
    for i,(name,r) in enumerate(results.items(),1):
        ax=fig.add_subplot(2,2,i,projection='3d'); p=r['p']; pd=r['pd']; origin=pd[0]
        # Plot displacement relative to the starting pose, in centimetres.
        x=100*(pd-origin); y=100*(p-origin)
        ax.plot(*x.T,'--',color='#d97706',lw=2,label='Desired'); ax.plot(*y.T,color='#176a9b',lw=1.8,label='Actual')
        ax.scatter(*y[-1],s=22,color='#176a9b'); ax.set_title(name.title(),pad=10); ax.set_xlabel('Δx (cm)',labelpad=4); ax.set_ylabel('Δy (cm)',labelpad=4); ax.set_zlabel('Δz (cm)',labelpad=4)
        for axis in (ax.xaxis,ax.yaxis,ax.zaxis): axis.set_major_locator(MaxNLocator(nbins=4))
        extent=max(2.,float(np.max(np.abs(np.r_[x,y])))*1.1); ax.set(xlim=(-extent,extent),ylim=(-extent,extent),zlim=(-extent,extent)); ax.set_box_aspect((1,1,1)); ax.view_init(elev=25,azim=-60)
        if i==1: handles,labels=ax.get_legend_handles_labels()
    fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,.94),ncol=2,frameon=False)
    fig.subplots_adjust(left=.055,right=.91,bottom=.07,top=.88,hspace=.32,wspace=.24); fig.savefig(out/'trajectory_comparison.png'); plt.close(fig)
    fig,axes=plt.subplots(2,1,figsize=(10,6),sharex=True); fig.suptitle(f'Pose tracking errors | {backend_name} backend',fontweight='bold',fontsize=15)
    for name,r in results.items():
        axes[0].plot(r['t'],1000*np.linalg.norm(r['e'][:,:3],axis=1),label=name.title()); axes[1].plot(r['t'],np.degrees(np.linalg.norm(r['e'][:,3:],axis=1)),label=name.title())
    for ax,y in zip(axes,('Position error (mm)','Orientation error (deg)')):
        ax.set_ylabel(y); ax.axvline(MOVE_TIME,color='.5',ls=':',label='_nolegend_'); ax.grid(alpha=.22); ax.legend(ncol=4,fontsize=8,loc='upper right')
    axes[1].set_xlabel('Time (s)'); fig.tight_layout(rect=(0,0,1,.95)); fig.savefig(out/'tracking_errors.png',bbox_inches='tight'); plt.close(fig)
    r=results['combined'] if 'combined' in results else next(iter(results.values()))
    fig=plt.figure(figsize=(7.8,6.4)); ax=fig.add_subplot(111,projection='3d'); ax.set_title(f'Panda link-center visualization | {r["metrics"]["profile"]}',fontweight='bold')
    for pts,label,style in zip(r['skeletons'],('Initial','At end of motion','Final'),(':','--','-')): ax.plot(*pts.T,style,marker='o',ms=4,label=label)
    ax.plot(*r['pd'].T,color='#d97706',alpha=.7,label='Desired EE path'); ax.set(xlabel='x (m)',ylabel='y (m)',zlabel='z (m)',xlim=(-.6,.6),ylim=(-.6,.6),zlim=(0,1.2)); ax.set_box_aspect((1,1,1)); ax.legend(fontsize=8); fig.subplots_adjust(left=.04,right=.88,bottom=.10,top=.89); fig.savefig(out/'robot_motion.png'); plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend',choices=['pinocchio','numpy'],default='pinocchio')
    parser.add_argument('--urdf',type=Path,default=DEFAULT_URDF)
    parser.add_argument('--output',type=Path,default=None)
    parser.add_argument('--profile',choices=['all',*NAMES],default='all')
    args=parser.parse_args()
    out=args.output or Path(__file__).parent/'runs'/args.backend; out.mkdir(parents=True,exist_ok=True)
    try: backend=(PinocchioBackend if args.backend=='pinocchio' else NumpyBackend)(args.urdf)
    except ModuleNotFoundError as e: parser.exit(2,f'Missing dependency: {e}. Install requirements-pinocchio.txt or explicitly select --backend numpy.\n')
    results={}
    for name in NAMES if args.profile=='all' else (args.profile,):
        r=evaluate(backend,name); results[name]=r; save_trace(r,out,name); print(json.dumps(r['metrics']),flush=True)
    with (out/'metrics.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(next(iter(results.values()))['metrics'])); writer.writeheader(); writer.writerows(r['metrics'] for r in results.values())
    metadata={'backend':args.backend,'dt_s':DT,'move_time_s':MOVE_TIME,'hold_time_s':HOLD_TIME,'trace_stride':10,'numpy_version':np.__version__,'model':args.urdf.name}
    if args.backend=='pinocchio': metadata['pinocchio_version']=backend.pin.__version__
    (out/'run_info.json').write_text(json.dumps(metadata,indent=2)+'\n')
    if args.profile=='all': plot_results(results,out,args.backend)

if __name__=='__main__': main()

"""Locked external validation adapter. Does NOT fetch or assert an independent data set exists.
Inputs: NPZ weights (subjects,nodes,nodes), lengths matching or common (nodes,nodes).
Use structural, nonnegative tractography weights. One matrix per independent participant.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import argparse,hashlib,json
from pathlib import Path
import numpy as np,pandas as pd
from scipy.sparse.csgraph import connected_components
from scipy.stats import wilcoxon
from graph_helpers import graph
from structural import bins,gw,moves4,constraints

def run(weights,lengths,seed=78502,reps=20):
    rows=[]
    for k,A in enumerate(weights):
        n=len(A)
        if not np.all(np.isfinite(A)) or np.any(A<0) or not np.allclose(A,A.T) or np.any(np.diag(A)!=0):
            raise ValueError(f'Matrix {k+1}: finite, symmetric, nonnegative, zero diagonal required; no silent fixes.')
        if connected_components(A>0,directed=False)[0]!=1:
            rows.append(dict(index=k+1,n=n,status='excluded_disconnected'));continue
        i,j,t=graph(A);g=A[i,j].astype(float).copy();g/=np.median(g)
        if lengths is not None:
            D=lengths if lengths.ndim==2 else lengths[k];length=D[i,j]
            if np.any(~np.isfinite(length)) or np.any(length<=0):raise ValueError(f'Matrix {k+1}: missing/invalid positive edge distance')
            b=bins(length,10)
        else:b=np.zeros(len(g),int)
        rng=np.random.default_rng(seed+k);real=gw(n,i,j,t,g)
        sims=[]
        for r in range(reps):
            gg=g.copy()
            for z in np.unique(b):
                ix=np.flatnonzero(b==z);gg[ix]=rng.permutation(g[ix])
            sims.append(gw(n,i,j,t,gg))
        rows.append(dict(index=k+1,n=n,n_edges=len(g),status='included',null='N1',real=real,null_median=np.median(sims),delta=real-np.median(sims),length_control=lengths is not None))
        moves=moves4(n,i,j,b);target=constraints(n,i,j,g,b)
        if len(moves):
            sim=[];errs=[];drift=[];snap=[]
            for chain in range(2):
                gg=g.copy()
                for r in range(reps//2):
                    for ee in moves[rng.integers(len(moves),size=max(1200,len(g)//2))]:
                        lo=-min(gg[ee[0]],gg[ee[2]])*.999999;hi=min(gg[ee[1]],gg[ee[3]])*.999999
                        gg[ee]+=rng.uniform(lo,hi)*np.array([1,-1,1,-1])
                    sim.append(gw(n,i,j,t,gg));errs.append(np.max(np.abs(constraints(n,i,j,gg,b)-target))/max(target));drift.append(np.abs(g-gg).sum()/g.sum())
                snap.append(drift[-1])
            rows.append(dict(index=k+1,n=n,n_edges=len(g),status='included',null='N2',real=real,null_median=np.median(sim),delta=real-np.median(sim),length_control=lengths is not None,move_coverage=len(np.unique(moves))/len(g),max_constraint_error=max(errs),end_chain1_l1=snap[0],end_chain2_l1=snap[1]))
        else:rows.append(dict(index=k+1,n=n,status='N2_no_move',null='N2'))
    return pd.DataFrame(rows)

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--input',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--source',required=True,help='Exact DOI, archive and verification of cohort independence');ap.add_argument('--smoke-test',action='store_true');a=ap.parse_args()
    x=np.load(a.input,allow_pickle=False);W=x['weights'];L=x['lengths'] if 'lengths' in x else None
    if W.ndim!=3 or W.shape[1]!=W.shape[2]:raise ValueError('weights must be subject x node x node')
    if len(W)<30 and not a.smoke_test:raise ValueError('Planned minimum 30 participants; use --smoke-test only for debugging, never evidence')
    if L is not None and L.shape not in (W.shape,W.shape[1:]):raise ValueError('lengths shape mismatch')
    a.out.mkdir(parents=True,exist_ok=True);d=run(W,L);d.to_csv(a.out/'external_subjects.csv',index=False)
    summary=[];rng=np.random.default_rng(61919)
    for nm,e in d[d.status=='included'].groupby('null'):
        ds=e.delta.to_numpy();b=np.median(ds[rng.integers(len(ds),size=(10000,len(ds)))],axis=1)
        summary.append(dict(null=nm,included=len(ds),expected=len(W),median_delta=np.median(ds),ci_low=np.quantile(b,.025),ci_high=np.quantile(b,.975),positive=int((ds>0).sum()),p=wilcoxon(ds,alternative='greater').pvalue if np.any(ds) else 1))
    s=pd.DataFrame(summary)
    if not s.empty:
        s['p_holm']=np.minimum(1,2*s.p)
        # Bonferroni conservative over two nulls; not falsely labelled Holm
        s.rename(columns={'p_holm':'p_bonferroni'},inplace=True)
        s['passes_directional_check']=(s.included>=30)&(s.ci_low>0)&(s.p_bonferroni<.05)&(L is not None)&(not a.smoke_test)
    s.to_csv(a.out/'external_summary.csv',index=False)
    (a.out/'external_metadata.json').write_text(json.dumps(dict(source=a.source,sha256=hashlib.sha256(a.input.read_bytes()).hexdigest(),smoke_test=a.smoke_test,length_control=L is not None,n_input=len(W),note='Independence must be verified by investigator; finite nulls are not proven stationary. No automatic biological claim.'),indent=2))
if __name__=='__main__':main()

"""Longer finite-step N2 sensitivity on ten deterministic participants per atlas."""
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
import argparse
import numpy as np,pandas as pd
from scipy.io import loadmat
from concurrent.futures import ProcessPoolExecutor
from graph_helpers import graph
from structural import gw,bins,moves4,constraints
def worker(job):
 n,id,a,l=job;rng=np.random.default_rng(7523+n*1000+id)
 i,j,t=graph(a);g=a[i,j].copy();g/=np.median(g);b=bins(l[i,j],10);mv=moves4(n,i,j,b);real=gw(n,i,j,t,g);ref=constraints(n,i,j,g,b);out=[]
 for chain in [1,2]:
  x=g.copy()
  for k in range(1,13):
   for ee in mv[rng.integers(len(mv),size=5000)]:
    lo=-min(x[ee[0]],x[ee[2]])*.999999;hi=min(x[ee[1]],x[ee[3]])*.999999;dd=rng.uniform(lo,hi);x[ee]+=dd*np.array([1,-1,1,-1])
   out.append(dict(n=n,subject=id+1,chain=chain,steps=k*5000,real=real,null=gw(n,i,j,t,x),L1=np.abs(x-g).sum()/g.sum(),constraint_error=np.max(abs(constraints(n,i,j,x,b)-ref))/ref.max()))
 return out
def main():
 p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();rows=[]
 for f in sorted(a.data.glob('*.mat')):
  d=loadmat(f);n=len(d['SIFT2'][0,0])
  with ProcessPoolExecutor(max_workers=5) as e:
   for r in e.map(worker,[(n,k,d['SIFT2'][0,k],d['standard_length'][0,k]) for k in range(0,100,10)]):rows.extend(r)
  print('long chain',n,flush=True)
 pd.DataFrame(rows).to_csv(a.out/'long_null.csv',index=False)
if __name__=='__main__':main()

"""Data parsing and graph helpers for EMCT."""
import numpy as np

def graph(a):
    n=len(a); i,j=np.where(np.triu(a>0,1)); m=len(i)
    ind=np.full((n,n),-1); ind[i,j]=ind[j,i]=np.arange(m)
    ts=[]
    for u,v in zip(i,j):
        w=np.flatnonzero((ind[u]>=0)&(ind[v]>=0)&(np.arange(n)>v))
        ts.extend(zip(np.full(len(w),ind[u,v]),ind[u,w],ind[v,w]))
    t=np.array(ts,dtype=int).reshape(-1,3)
    return i,j,t

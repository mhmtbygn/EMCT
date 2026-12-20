"""Regenerate summary tables and summary figures from saved CSV outputs."""
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
import numpy as np,pandas as pd,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon,t
from scipy.stats import nct
from pathlib import Path
from nifti_helpers import read_nii
import argparse
def main():
 p=argparse.ArgumentParser();p.add_argument('--results',type=Path,required=True);p.add_argument('--data',type=Path,required=True);p.add_argument('--figures',type=Path,required=True);a=p.parse_args()
 R=a.results;F=a.figures;F.mkdir(exist_ok=True,parents=True)
 def read(x):return pd.read_csv(R/(x+'.csv'))
 def write(d,x):d.to_csv(R/(x+'.csv'),index=False)
 rng=np.random.default_rng(92821)
 s=read('structural_subjects');nu=read('structural_nulls');ab=read('structural_ablation');pr=read('probe_geometry');fl=read('fluid_insample');sp=read('fluid_spatial_holdout');lo=read('fluid_mouse_holdout');se=read('fluid_sensitivity');speed=read('speed_summary')
 th=read('theorem_tests');co=read('compliance');st=read('stability');ad=read('adaptive');me=read('memory_trace');lg=read('logic');sr=read('sr_latch');dl=read('d_latch');ri=read('ring')
 # Participant means before inference; bootstrap participant differences.
 z=nu.groupby(['n','subject','family']).agg(real=('real','first'),null=('null','mean'),nrep=('rep','size')).reset_index();z['delta']=z.real-z.null
 rows=[]
 for (n,f),d in z.groupby(['n','family']):
  dd=d.delta.to_numpy();ci=np.quantile(np.median(rng.choice(dd,(10000,len(dd)),replace=True),axis=1),[.025,.975])
  rows.append(dict(n=n,family=f,real=d.real.median(),null=d.null.median(),delta=np.median(dd),lo=ci[0],hi=ci[1],dz=dd.mean()/dd.std(ddof=1),positive=(dd>0).sum(),p=wilcoxon(dd).pvalue,subjects=len(dd),reps=d.nrep.min()))
 ns=pd.DataFrame(rows);order=np.argsort(ns.p.to_numpy());p0=ns.p.to_numpy()[order];adj=np.maximum.accumulate(p0*np.arange(len(p0),0,-1));ns['p_holm']=0.;ns.loc[ns.index[order],'p_holm']=np.minimum(adj,1);write(ns,'null_summary')
 # chain diagnostics (same start, independent RNG paths; not convergence proof)
 n2=nu[nu.family=='N2'];ch=n2.groupby(['n','subject','chain']).null.mean().unstack('chain');late=n2.groupby(['n','subject','chain']).apply(lambda d:d[d.step>=6].null.mean()-d[d.step<=5].null.mean(),include_groups=False)
 dg=n2.groupby('n').agg(L1=('L1','median'),coverage=('coverage','median'),constraint_error=('constraint_error','max'),moves=('move_count','median')).reset_index()
 dg['chain_mean_absdiff']=dg.n.map((ch[1]-ch[2]).abs().groupby('n').median());dg['late_minus_early']=dg.n.map(late.groupby('n').median());write(dg,'chain_diagnostics')
 abm=ab.groupby(['n','subject','method']).agg(eff_loss=('eff_loss','mean'),K_change=('K_change','mean'),cc=('components','max')).reset_index()
 absum=abm.groupby(['n','method']).agg(eff_loss=('eff_loss','median'),K_change=('K_change','median'),disconnect=('cc',lambda x:(x>1).sum()),N=('cc','size'),finite_K=('K_change','count')).reset_index();write(absum,'ablation_summary')
 pr0=pr.groupby(['n','subject','selection','probes']).mean(numeric_only=True).reset_index();prs=pr0.groupby(['n','selection','probes']).median(numeric_only=True).reset_index();write(prs,'probe_summary')
 # Per animal average over planes/folds. Model improvements are paired and descriptive (n=5).
 fish=[]
 for lab,d in [('in_sample',fl),('spatial',sp),('mouse_out',lo)]:
  v=d.groupby(['mouse','step','order'])[['observed_hot4','predicted_hot4','ratio','logloss','KL_bits']].mean().reset_index();v['split']=lab;fish.append(v)
 fa=pd.concat(fish,ignore_index=True);write(fa,'fluid_animal_summary')
 fi=fa.groupby(['split','step','order'])[['observed_hot4','predicted_hot4','ratio','logloss','KL_bits']].median().reset_index();write(fi,'fluid_summary')
 piv=fa.pivot(index=['split','mouse','step'],columns='order',values='logloss').reset_index();piv['pairwise_gain']=piv[1]-piv[2];piv['third_gain']=piv[2]-piv[3];piv['fourth_gain']=piv[3]-piv[4];write(piv,'fluid_order_increments')
 # Design power normal paired differences; analytic detection and Monte Carlo TOST under true zero.
 power=[];NMC=150000
 for n in [15,19,24,34,36,46,60,90,123]:
  df=n-1;crit=t.ppf(.975,df);nc=.8*np.sqrt(n);det=nct.sf(crit,df,nc)+nct.cdf(-crit,df,nc)
  if not np.isfinite(det):det=1.0-nct.cdf(crit,df,nc)
  if not np.isfinite(det):det=np.mean(np.abs(rng.normal(.8,1/np.sqrt(n),NMC))*np.sqrt(n)/np.sqrt(rng.chisquare(df,NMC)/df)>crit)
  mean=rng.normal(0,1/np.sqrt(n),NMC);sd=np.sqrt(rng.chisquare(df,NMC)/df);half=t.ppf(.95,df)*sd/np.sqrt(n)
  eq=np.mean((mean-half>-.5)&(mean+half<.5))
  power.append(dict(n=n,detection_dz_0_8=det,equivalence_margin_0_5=eq,simulation_n=NMC))
 pow=pd.DataFrame(power);write(pow,'planned_power')
 plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.titlesize':10,'axes.labelsize':9,'xtick.labelsize':8,'ytick.labelsize':8,'legend.fontsize':7,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':260})
 cols=['#43a4c3','#246ca6','#753c97'];atl=[68,200,360]
 def save(fig,name):fig.savefig(F/f'{name}.png',dpi=260,facecolor='white');plt.close(fig)
 # structural nulls: structural, preserve main graphic area 1.34 ratio
 fig,axs=plt.subplots(2,2,figsize=(8.4,6.26),layout='constrained')
 for k,n in enumerate(atl):
  d=ns[ns.n==n];x=np.arange(4)+(k-1)*.18
  axs[0,0].errorbar(x,100*d.delta,yerr=[100*(d.delta-d.lo),100*(d.hi-d.delta)],fmt='o',c=cols[k],label=str(n),capsize=3)
 axs[0,0].set(xticks=range(4),xticklabels=['N1','N2','N3','N4'],ylabel='Real − null (percentage points)',title='(a) Paired GWTS differences');axs[0,0].legend(title='Regions')
 for k,n in enumerate(atl):
  d=z[(z.n==n)&(z.family=='N2')];axs[0,1].scatter(d.null,d.real,s=10,c=cols[k],alpha=.65,label=str(n))
 axs[0,1].plot([.35,.55],[.35,.55],'--',c='gray');axs[0,1].set(xlabel='N2 mean GWTS',ylabel='Real GWTS',title='(b) Strict null, every participant')
 names=['GWTS_product','gain','leverage','weight','resistance','triangle_count','matched','closure'];labs=['Motif','Gain','Leverage','Weight','Resistance','Triangles','Matched','Closure']
 for k,n in enumerate(atl):
  d=absum[absum.n==n].set_index('method').loc[names];axs[1,0].bar(np.arange(len(names))+(k-1)*.24,100*d.eff_loss,width=.23,color=cols[k],label=str(n))
 axs[1,0].set(xticks=range(len(names)),xticklabels=labs,ylabel='Effective-conductance loss (%)',title='(c) 5% edge removal');axs[1,0].tick_params(axis='x',rotation=35)
 for k,n in enumerate(atl):
  d=pr0[(pr0.n==n)&(pr0.selection=='motif')];q=d.groupby('probes').eff_rank.median();axs[1,1].plot(q.index,q.values,'o-',c=cols[k],label=str(n))
 axs[1,1].set(xticks=[1,2,5],xlabel='Source probes',ylabel='Spectral participation rank',title='(d) Source-conditioned write geometry');axs[1,1].legend(title='Regions');save(fig,'structural_nulls')
 # fluid patterns: fluid slices + heldout models + residual
 fig=plt.figure(figsize=(8.4,5.99),layout='constrained');gs=fig.add_gridspec(3,5,height_ratios=[1.15,1,1])
 ax=[]
 for k,f in enumerate(sorted(a.data.glob('*.nii'))):
  ar,h=read_nii(f.read_bytes());mask=np.isfinite(ar);zz=np.argmax(mask.sum((0,1)));A=fig.add_subplot(gs[0,k]);ax.append(A);im=A.imshow(np.log10(np.maximum(ar[:,:,zz].T,1e-6)),origin='lower',cmap='viridis',vmin=-3,vmax=2);A.set_title(f.stem.split('_')[0]);A.axis('off')
 fig.colorbar(im,ax=ax,label='log₁₀ speed (µm/s)',shrink=.9)
 A=fig.add_subplot(gs[1:,0:2]);B=fig.add_subplot(gs[1:,2:]);cl=['#777','#1a847b','#c56d26','#713b91']
 for k,split in enumerate(['spatial','mouse_out']):
  for order in [1,2,3,4]:
   v=fi[(fi.split==split)&(fi.order==order)];A.plot(v.step*100,v.logloss,'o-' if split=='spatial' else 's--',c=cl[order-1],alpha=.9,label=f'{order}: '+('block' if k==0 else 'mouse') if k==0 else None)
  for order in [2,3,4]:
   v=fi[(fi.split==split)&(fi.order==order)];B.plot(v.step*100,v.ratio,'o-' if split=='spatial' else 's--',c=cl[order-1],label=f'Order {order}, '+('block' if k==0 else 'mouse'))
 A.set(xlabel='Square side (µm)',ylabel='Test cross entropy (bits/pattern)',title='(b) Held-out full-pattern prediction');A.legend(title='Model order',ncol=2)
 B.axhline(1,ls='--',c='gray');B.set(xlabel='Square side (µm)',ylabel='Observed / predicted all-high',title='(c) Signed higher-order residual');B.legend(ncol=1);save(fig,'fluid_patterns')
 # theorem checks: theorem checks, compact strip
 fig,axs=plt.subplots(1,3,figsize=(8.4,2.6),layout='constrained')
 x=np.linspace(0,1,500);axs[0].plot(x,x*np.sqrt(1-x),color='#168a82');axs[0].axvline(2/3,ls='--',c='gray');axs[0].set(xlabel='Leverage',ylabel='Normalized gain',title='(a) Unit-dipole gain')
 for C,mark in [(0,'o'),(1,'s')]:
  d=co[(co.compliance==C)&(co.period==20)];axs[1].loglog(d.amp,np.maximum(d.odd_norm,1e-18),mark+'-',label=f'C={C}')
 axs[1].set(xlabel='Modulation amplitude',ylabel='Orientation-odd mean',title='(b) Pump example');axs[1].legend()
 for r in [1,5,20]:axs[2].plot(np.logspace(-2,3,100),r/2*np.log2(1+np.logspace(-2,3,100)/r),label=f'r={r}')
 axs[2].set(xscale='log',xlabel='Total SNR bound',ylabel='Bits per observation',title='(c) Capacity bound');axs[2].legend();save(fig,'theorem_checks')
 # write rank memory: rank and memory
 fig,axs=plt.subplots(1,3,figsize=(8.4,2.4),layout='constrained')
 axs[0].scatter(th.predicted_rank,th['rank'],s=8,c='#168a82',alpha=.5);x=[0,th.predicted_rank.max()];axs[0].plot(x,x,'--',c='gray');axs[0].set(xlabel='Cographic potential rank',ylabel='Computed rank',title='(a) Topology, 300 trials')
 for k,n in enumerate(atl):
  v=prs[(prs.n==n)&(prs.selection=='motif')];axs[1].plot(v.probes,v.eff_rank,'o-',color=cols[k],label=str(n))
 axs[1].set(xticks=[1,2,5],xlabel='Probes',ylabel='Effective rank',title='(b) Anisotropy');axs[1].legend()
 for ok,marker in [(False,'x'),(True,'o')]:
  d=ad[ad.distinct_final_states==ok];axs[2].scatter(d.elasticity,d.attractor_gap,s=35,marker=marker,label='Two endpoints' if ok else 'One endpoint')
 axs[2].axvline(1,ls='--',color='gray');axs[2].set(xlabel='Local elasticity',ylabel='Endpoint conductance gap',title='(c) Instability ≠ bistability');axs[2].legend();save(fig,'write_rank_memory')
 # logic feedback: logic and feedback traces
 fig,axs=plt.subplots(2,2,figsize=(8.4,5.9),layout='constrained')
 for op,d in lg.groupby('operation'):axs[0,0].plot(d.noise,100*d.error_rate,'o-',label=op)
 axs[0,0].axvline(.03,color='gray',ls='--');axs[0,0].set(xlabel='Bounded noise',ylabel='Band errors (%)',title='(a) 8,000 trials per operation');axs[0,0].legend()
 axs[0,1].plot(sr.t,sr.Q,label='Q');axs[0,1].plot(sr.t,sr.Qbar,label='Q̄');axs[0,1].plot(sr.t,1-sr.set_n,ls=':',label='Set pulse');axs[0,1].plot(sr.t,1-sr.reset_n,ls=':',label='Reset pulse');axs[0,1].set(xlabel='Dimensionless time',title='(b) SR latch',ylim=(-.05,1.05));axs[0,1].legend(ncol=2)
 axs[1,0].step(dl.t,dl.D,label='D',where='post',alpha=.6);axs[1,0].step(dl.t,dl.E,label='Enable',where='post',alpha=.6);axs[1,0].plot(dl.t,dl.Q,label='Q',lw=2);axs[1,0].set(xlabel='Dimensionless time',title='(c) Gated D latch');axs[1,0].legend()
 dd=ri[ri.t>60];axs[1,1].plot(dd.t,dd.y1,label='1');axs[1,1].plot(dd.t,dd.y2,label='2');axs[1,1].plot(dd.t,dd.y3,label='3');axs[1,1].set(xlabel='Dimensionless time',title='(d) Three-stage inverter ring');axs[1,1].legend();save(fig,'logic_feedback')
 # stability time: stability and time
 fig,axs=plt.subplots(1,3,figsize=(8.4,3.1),layout='constrained')
 axs[0].scatter(st.loop_ratio,st.real_eig,s=8,c='#367eaa');axs[0].axvline(1,ls='--',c='gray');axs[0].axhline(0,ls=':',c='gray');axs[0].set(xlabel='Loop gain / decay product',ylabel='Max Re(eigenvalue)',title='(a) Sampled systems')
 d=st[st.bound>0];axs[1].scatter(d.bound,-d.real_eig,s=9,c='#168a82');x=[0,max(d.bound.max(),(-d.real_eig).max())];axs[1].plot(x,x,'--',c='gray');axs[1].set(xlabel='Guaranteed decay rate',ylabel='Linear asymptotic decay',title='(b) Sufficient bound')
 for nm,marker in [('median','o'),('p90','s'),('p99','^'),('max','x')]:axs[2].plot(range(1,6),100/speed[nm],marker+'-',label=nm)
 axs[2].axhline(.001,ls='--',c='gray');axs[2].set(yscale='log',xticks=range(1,6),xlabel='Mouse',ylabel='100 µm advection time (s)',title='(c) Not a signalling bound');axs[2].legend();save(fig,'stability_time')
 # adaptive physical scales: adaptive protocol and physical estimates
 fig,axs=plt.subplots(1,3,figsize=(8.4,3),layout='constrained')
 axs[0].plot(me.t,me.g1,label='g₁');axs[0].plot(me.t,me.g2,label='g₂');axs[0].axvspan(20,40,alpha=.12,color='blue');axs[0].axvspan(85,105,alpha=.12,color='blue');axs[0].axvline(150,ls='--',c='gray');axs[0].set(xlabel='Dimensionless time',ylabel='Conductance',title='(a) Imposed pulses / reset');axs[0].legend()
 kb=1.380649e-23;T=310.15;mu=.69e-3;L=100e-6
 for nm,marker in [('median','o'),('p90','s'),('p99','^'),('max','x')]:
  u=speed[nm]*1e-6;energy=mu*u*L**2/(kb*T*np.log(2));axs[1].scatter(100/speed[nm],energy,marker=marker,label=nm);axs[2].scatter(speed[nm],speed[nm]*100/390,marker=marker,label=nm)
 axs[1].set(xscale='log',yscale='log',xlabel='Advection time (s)',ylabel='Viscous scale / kBT ln 2',title='(b) Geometry-dependent scale');axs[1].legend()
 axs[2].axhline(1,ls='--',c='gray');axs[2].set(xscale='log',yscale='log',xlabel='Speed (µm/s)',ylabel='Ion Péclet (D*=390 µm²/s)',title='(c) Advection vs diffusion');save(fig,'adaptive_physical_scales')
 # planned power: proposed design and simulated planning
 fig,axs=plt.subplots(1,2,figsize=(8.4,5.1),layout='constrained',gridspec_kw={'width_ratios':[1.25,1]})
 ax=axs[0];ax.axis('off');ax.set_title('(a) Proposed causal contrast (not performed)')
 boxes=[('Randomize sensory pattern and spatial flow',.84),('Write; measure flow, neural state, oxygen',.65),('Hold; verify neural silencing / carry-over',.46),('Probe; decode held-out compositional task',.27),('Compare flexible H1 vs H2; mediator intervention',.08)]
 for i,(v,y) in enumerate(boxes):
  ax.text(.5,y,v,ha='center',va='center',fontsize=8.5,bbox=dict(boxstyle='round,pad=.6',fc='#e7f2f5',ec='#478bad'),transform=ax.transAxes)
  if i<4:ax.annotate('',xy=(.5,y-.15),xytext=(.5,y-.07),xycoords='axes fraction',arrowprops={'arrowstyle':'->','color':'#555'})
 ax=axs[1];ax.plot(pow.n,pow.detection_dz_0_8,'o-',label='Detection, dz=0.8');ax.plot(pow.n,pow.equivalence_margin_0_5,'s-',label='TOST, ±0.5 SD');ax.axhline(.9,color='gray',ls='--');ax.set(xlabel='Animals (paired design)',ylabel='Power under stylized assumptions',ylim=(0,1.03),title='(b) Conditional power planning');ax.legend(loc='lower right');save(fig,'planned_power')
 print(ns.to_string(index=False));print(dg.to_string(index=False));print(fi.to_string(index=False));print(pow.to_string(index=False))
if __name__=='__main__':main()

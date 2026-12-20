"""Explicit exploratory adapter for Skoch et al. 2022 CSV connectivity probabilities.
Does not obtain data or imply cohort independence. No streamline distances are synthesized.
"""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--csv-dir',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
 files=sorted(a.csv_dir.glob('S[0-9][0-9][0-9].csv'))
 if not files:raise ValueError('Provide the curated individual structural probability CSV folder (not raw counts or fMRI).')
 weights=[];manifest=[]
 for f in files:
  x=np.loadtxt(f,delimiter=',')
  if x.shape!=(90,90) or not np.isfinite(x).all() or np.min(x)<0 or np.max(x)>1+1e-10 or not np.allclose(np.diag(x),0):raise ValueError(f'{f.name}: expected finite nonnegative 90×90 probability data with zero diagonal; format or schema requires manual review')
  weights.append((x+x.T)/2)
  manifest.append(dict(file=f.name,sha256=hashlib.sha256(f.read_bytes()).hexdigest(),asymmetry_frobenius=float(np.linalg.norm(x-x.T)/max(np.linalg.norm(x),1e-30))))
 np.savez_compressed(a.out/'external_osf_exploratory.npz',weights=np.stack(weights))
 (a.out/'osf_curation_metadata.json').write_text(json.dumps(dict(source='10.17605/OSF.IO/YW5VF; Skoch et al. 2022; investigators must establish independence',transform='arithmetic symmetrization of directed streamline probabilities; no lengths; exploratory only',files=manifest),indent=2))
if __name__=='__main__':main()

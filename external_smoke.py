"""Pipeline smoke test on 3 HCP subjects. NOT external validation."""
import argparse,subprocess,sys,tempfile
from pathlib import Path
import numpy as np
from scipy.io import loadmat
def main():
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    with tempfile.TemporaryDirectory() as td:
        s=Path(td)/'hcp_smoke.npz';d=loadmat(a.data/'aparc_acpc_connectome_data.mat')
        np.savez(s,weights=np.stack(d['SIFT2'][0,:3]),lengths=np.stack(d['standard_length'][0,:3]))
        subprocess.run([sys.executable,str(Path(__file__).resolve().parent/'external_validation.py'),'--input',str(s),'--out',str(a.out),'--source','HCP original supplied archive; three subjects; NOT external','--smoke-test'],check=True)
if __name__=='__main__':main()

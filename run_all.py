"""Recreate all EMCT outputs from the two original user-supplied archives."""
import argparse,hashlib,subprocess,sys,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parent
INPUTS={
 'connectome':'fb4ab259791cc718ac377a4cf0f5608eedf3ddf9e46ffd4b668875b09f8356ab',
 'speed':'84563dd3b653cf48259b7c34932589c2a6df390ace15c22ed54a2782413e58bd'}
def unpack(src,dst,extension,count,key):
    digest=hashlib.sha256(src.read_bytes()).hexdigest()
    if digest!=INPUTS[key]:
        raise ValueError(f'Input checksum mismatch: {src}, {digest}')
    dst.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(src) as z:
        files=[x for x in z.namelist() if x.endswith(extension) and not x.startswith('__MACOSX/')]
        if len(files)!=count:raise ValueError(f'Expected {count} {extension} files')
        for member in files:(dst/Path(member).name).write_bytes(z.read(member))
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--connectome',type=Path,required=True)
    p.add_argument('--speed',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--workers',type=int,default=5)
    a=p.parse_args();base=a.output.resolve()
    if base.exists() and any(base.iterdir()):raise ValueError('Use a new or empty output folder.')
    g=base/'data'/'connectome';s=base/'data'/'speed'
    unpack(a.connectome,g,'.mat',3,'connectome')
    unpack(a.speed,s,'.nii',5,'speed')
    result=base/'results';figures=base/'figures'
    result.mkdir();figures.mkdir()
    def run(script,*args):
        subprocess.run([sys.executable,str(ROOT/script),*map(str,args)],check=True)
    run('structural.py','--data',g,'--out',result,'--workers',a.workers)
    run('null_sensitivity.py','--data',g,'--out',result)
    run('probe_geometry.py','--data',g,'--out',result)
    run('fluid.py','--data',s,'--out',result)
    run('theory.py','--out',result)
    run('adaptive_fixed_points.py','--out',result)
    run('sequential.py','--out',result)
    run('summarize.py','--results',result,'--data',s,'--figures',figures)
    run('active_design.py','--data',g,'--out',result,'--workers',a.workers)
    run('design_robustness.py','--data',g,'--out',result,'--workers',a.workers)
    run('ensemble_design.py','--data',g,'--out',result,'--workers',a.workers)
    run('joint_power.py','--out',result)
    run('extension_figures.py','--results',result,'--figures',figures)
    run('external_smoke.py','--data',g,'--out',result/'external_smoke')
    run('boundary_observability.py','--data',g,'--out',result,'--workers',a.workers)
    run('copula_validation.py','--data',s,'--out',result)
    run('boundary_figures.py','--results',result,'--figures',figures)
    run('fluid_pattern_figure.py','--results',result,'--data',s,'--out',figures/'fluid_pattern_panels.png')
if __name__=='__main__':main()

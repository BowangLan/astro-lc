"""Independent small native DGEBRD and DORGBR controls, no astronomy I/O."""
import hashlib
import importlib.util
import json
import platform
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
def module(filename,name):
    spec=importlib.util.spec_from_file_location(name,Path(__file__).with_name(filename));result=importlib.util.module_from_spec(spec);spec.loader.exec_module(result);return result
primitives=module('centroid-closure-bidiagonal-reference.py','bidiagonal_primitives')
native=module('pca-general-svd-reference.py','bidiagonal_driver')
path=ROOT/'.cache/lightkurve-parity/pca-general-svd/bidiagonal-independent-native.json'
sources=[Path(__file__),Path(__file__).with_name('centroid-closure-bidiagonal-reference.py'),Path(__file__).with_name('pca-general-svd-reference.py')]
metadata={'sourceHashes':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()for p in sources},
          'nativeBinding':'Accelerate $NEWLAPACK DGEBRD/DORGBR','numpy':np.__version__,'platform':platform.platform(),'seed':0x424944494147}
if path.exists()and json.loads(path.read_text())['metadata']==metadata:
    print('Reusing',path);raise SystemExit
rng=np.random.default_rng(metadata['seed']);cases=[]
dimensions=[1,2,3,4,5,8,16,18,25]
shapes=[(m,n)for m in dimensions for n in dimensions]+[(5,50),(50,5),(18,50),(50,18),(25,50),(50,25),(1,50),(50,1),(2,49),(49,2),
        (5,136),(18,136),(5,512),(18,512),(136,5),(136,18),(512,5),(512,18)]
for m,n in shapes:
    for group in ['normal','positive','zero','rank-deficient','triangular','binary-scaled','mixed-scale']:
        for trial in range(2):
            a=rng.normal(size=(m,n))
            if group=='positive':a=abs(a)
            if group=='zero':a[:]=0.
            if group=='rank-deficient':a[:,-1]=a[:,0]
            if group=='triangular':a=np.triu(a)if m>=n else np.tril(a)
            if group=='binary-scaled':a*=2.**(-300 if trial==0 else 300)
            if group=='mixed-scale':a*=np.exp2(rng.integers(-60,60,size=(m,n)))
            packed,d,e,tq,tp=native.bidiagonal_factor(a)
            cases.append({'id':f'{group}-{m}-{n}-{trial}','shape':[m,n],'input':a.tolist(),
                'packed':packed.tolist(),'diagonal':d.tolist(),'offdiagonal':e.tolist(),
                'tauq':tq.tolist(),'taup':tp.tolist(),**primitives.orthogonal_factors(packed,tq,tp)})
path.write_text(json.dumps({'metadata':metadata,'cases':cases},separators=(',',':'))+'\n')
print('Captured',len(cases),'independent DGEBRD/DORGBR cases')

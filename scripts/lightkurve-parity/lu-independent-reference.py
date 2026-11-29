"""Reusable independent DGESV factor references for the portable LU implementation.

This captures only synthetic matrices. Existing receipts are reused when the
seed, generator, native packages, and BLAS configuration are unchanged.
"""
import gzip,hashlib,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent))
from reference import ROOT,clean,write_json
import numpy as np
import scipy
from scipy.linalg import lapack

def main():
 directory=ROOT/'.cache/lightkurve-parity/lu-independent';directory.mkdir(exist_ok=True)
 manifest=directory/'manifest.json'
 metadata={'seed':0x4C55494E4450,'generatorSha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
           'numpy':np.__version__,'scipy':scipy.__version__,'blas':np.__config__.CONFIG.get('Build Dependencies',{}).get('blas',{})}
 if manifest.exists():
  old=json.loads(manifest.read_text())
  if old.get('metadata')==metadata and all((ROOT/c['path']).exists()and hashlib.sha256((ROOT/c['path']).read_bytes()).hexdigest()==c['sha256']for c in old['cases']):
   print('Reused',len(old['cases']),'independent native factorizations');return
 rng=np.random.default_rng(metadata['seed']);records=[];fixtures=[]
 for n in [12,13,14,15,16,17,20,23,27,31,32,36,43,59,61,63,64,65,71,73,75,81,96,128,166,212,257,317]:
  for group in ['signed','gram','scaled-gram']:
   for trial in range(2):
    if group=='signed':a=rng.normal(size=(n,n));a+=np.eye(n)*.1
    else:
     design=rng.normal(size=(n*2,n));a=design.T@design+np.eye(n)*.1
     if group=='scaled-gram':a=np.ldexp(a,int(rng.integers(-200,201)))
    b=rng.normal(size=n);lu,piv,coefficients,info=lapack.dgesv(a,b)
    assert info==0
    case={'id':f'{group}-{n}-{trial}','group':group,'normal':a,'target':b,'nativeDgesvLu':lu,'nativeDgesvPivots':piv,'nativeCoefficients':coefficients,'info':int(info)}
    path=directory/f"{case['id']}.json.gz"
    with gzip.open(path,'wt')as stream:json.dump(clean(case),stream,separators=(',',':'))
    records.append({'id':case['id'],'group':group,'n':n,'path':str(path.relative_to(ROOT)),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
    if trial==0 and ((group=='signed'and n in [13,20,64,71])or(group=='gram'and n==63)or(group=='scaled-gram'and n==65)):
     fixtures.append({'id':case['id'],'normal':a,'lu':lu,'pivots':piv,'info':int(info)})
 write_json(manifest,{'metadata':metadata,'cases':records})
 write_json(ROOT/'apps/web/tests/fixtures/lapack-lu-reference.json',{'metadata':metadata,'cases':fixtures})
 print('Captured',len(records),'independent native factorizations')
if __name__=='__main__':main()

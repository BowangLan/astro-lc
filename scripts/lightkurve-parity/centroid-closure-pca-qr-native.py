"""Expose identical-input native QR reflectors and norm controls."""
import sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent))
from reference import ROOT,write_json
import numpy as np
from scipy.linalg import blas,lapack
cases=[]
for path in sorted((ROOT/'.cache/lightkurve-parity/pca-closure-internal').glob('*.json')):
 x=json.loads(path.read_text())
 if 'matrices'not in x:continue
 for stage in x['stages']:
  for op in stage['operations']:
   if op['kind']!='qr':continue
   a=np.asarray(x['matrices'][op['input']['sha256']]['values'])
   q=np.asarray(x['matrices'][op['result'][0]['sha256']]['values'])
   packed,tau,work,info=lapack.dgeqrf(a)
   explicit,work,info=lapack.dorgqr(packed,tau)
   assert np.array_equal(q,explicit)
   alpha,tail,t=lapack.dlarfg(len(a),a[0,0],a[1:,0])
   assert alpha==packed[0,0] and t==tau[0] and np.array_equal(tail,packed[1:,0])
   v=packed[:,0].copy();v[0]=1
   first_work=blas.dgemv(1,a[:,1:],v,trans=1)
   first_update=blas.dger(-tau[0],v,first_work,a=a[:,1:])
   cases.append({'firstWork':first_work,'firstUpdate':first_update,'firstUpdateUpperRowExact':np.array_equal(first_update[0,:],packed[0,1:]),'id':path.stem+':'+stage['name'],'input':a,'packed':packed,'tau':tau,'q':q,
                 'firstNorm':blas.dnrm2(a[1:,0]),'firstBeta':alpha,'firstTau':t})
write_json(ROOT/'.cache/lightkurve-parity/pca-qr-kernel-native.json',cases)
print(len(cases))

"""Trace native LAPACK QR as individual reflectors and BLAS updates."""
import json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent))
from reference import ROOT,write_json
import numpy as np
from scipy.linalg import blas,lapack
out=[]
for x in json.loads((ROOT/'.cache/lightkurve-parity/pca-qr-kernel-native.json').read_text()):
 a=np.array(x['input'],order='F');expected=np.asarray(x['packed']);m,n=a.shape;steps=[]
 for k in range(n):
  column=a[k:,k].copy();alpha,tail,tau=lapack.dlarfg(m-k,column[0],column[1:]);norm=blas.dnrm2(column[1:])
  a[k+1:,k]=tail;a[k,k]=1
  if k+1<n:
   work=blas.dgemv(1,a[k:,k+1:],a[k:,k],trans=1)
   a[k:,k+1:]=blas.dger(-tau,a[k:,k],work,a=a[k:,k+1:])
  else:work=np.array([])
  a[k,k]=alpha
  steps.append({'k':k,'column':column,'norm':norm,'beta':alpha,'tau':tau,'tail':tail,'work':work})
 out.append({'id':x['id'],'packedExact':bool(np.array_equal(a,expected)),'packedDifferent':int((a!=expected).sum()),'steps':steps})
write_json(ROOT/'.cache/lightkurve-parity/pca-qr-steps-native.json',out)
print([(x['id'],x['packedExact'],x['packedDifferent'])for x in out])

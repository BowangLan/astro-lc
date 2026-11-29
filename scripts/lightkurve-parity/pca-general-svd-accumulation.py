"""Same-input native DORMBR controls for complete-SVD independent witnesses."""
import ctypes
import importlib.util
import json
from pathlib import Path

import numpy as np
from scipy.linalg import lapack
from reference import ROOT, write_json

spec = importlib.util.spec_from_file_location('general_svd_native', Path(__file__).with_name('pca-general-svd-reference.py'))
native = importlib.util.module_from_spec(spec)
spec.loader.exec_module(native)
I,D,PI,PD = native.I,native.D,native.PI,native.PD
ormbr=native.routine('dormbr',[ctypes.c_char_p]*3+[PI]*3+[PD,PI,PD,PD,PI,PD,PI,PI])

def apply_br(packed,tau,c,vect,side,trans,k,padding=0):
    a=np.array(packed,order='F')
    rows,columns=c.shape
    values=np.zeros((max(rows,padding),columns),order='F')
    values[:rows]=c
    m,n,k,lda,ldc=I(rows),I(columns),I(k),I(a.shape[0]),I(values.shape[0])
    native.workspace_call(ormbr,[vect.encode(),side.encode(),trans.encode(),ctypes.byref(m),ctypes.byref(n),ctypes.byref(k),native.ptr(a),ctypes.byref(lda),native.ptr(tau),native.ptr(values),ctypes.byref(ldc)])
    return values[:rows].copy()

cases=[]
refs=json.loads((ROOT/'.cache/lightkurve-parity/pca-general-svd/independent.json').read_text())
for c in refs['cases']:
    a=np.asarray(c['input'])
    size=min(a.shape)
    if c['route']=='qr':
        packed,tau,_,_=lapack.dgeqrf(np.array(a,order='F'))
        triangular=np.triu(packed[:size,:size])
        q=lapack.dorgqr(packed.copy(),tau)[0]
    elif c['route']=='lq':
        packed,tau,q=native.lq_factor(a)
        triangular=np.tril(packed[:size,:size])
    else:
        triangular=a
        q=None
    packed,d,e,tauq,taup=native.bidiagonal_factor(triangular)
    s,u,vt=native.bidiagonal_svd(d,e,'U' if triangular.shape[0]>=triangular.shape[1] else 'L')
    m,n=triangular.shape
    left=np.zeros((m,size));left[:size]=u
    right=np.zeros((size,n));right[:,:size]=vt
    left=apply_br(packed,tauq,left,'Q','L','N',n,a.shape[0] if c['route']=='qr' else m)
    right=apply_br(packed,taup,right,'P','R','T',m)
    cases.append({'id':c['id'],'route':c['route'],'packed':packed,'tauq':tauq,'taup':taup,'diagonal':d,'offdiagonal':e,
                  'leafU':u,'leafVt':vt,'expectedU':left,'expectedVt':right,'reductionOrthogonal':q})
write_json(ROOT/'.cache/lightkurve-parity/pca-general-svd/independent-accumulation.json',{'cases':cases})
print('Captured',len(cases),'native DORMBR accumulation controls')

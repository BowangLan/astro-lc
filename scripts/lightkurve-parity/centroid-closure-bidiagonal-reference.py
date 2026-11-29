"""Capture native DGEBD2 reflector primitives from cached small PCA inputs."""
import ctypes
import hashlib
import json
import platform
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
directory = ROOT / '.cache/lightkurve-parity/pca-general-svd'
destination = directory / 'bidiagonal-native-operations.json'
lib = ctypes.CDLL('/System/Library/Frameworks/Accelerate.framework/Accelerate')
I, D = ctypes.c_int, ctypes.c_double
PI, PD = ctypes.POINTER(I), ctypes.POINTER(D)
fg = getattr(lib, 'dlarfg$NEWLAPACK'); fg.argtypes = [PI,PD,PD,PI,PD]; fg.restype=None
rf = getattr(lib, 'dlarf$NEWLAPACK'); rf.argtypes = [ctypes.c_char_p,PI,PI,PD,PI,PD,PD,PI,PD]; rf.restype=None
norm = lib.cblas_dnrm2; norm.argtypes=[I,PD,I]; norm.restype=D
org = getattr(lib,'dorgbr$NEWLAPACK');org.argtypes=[ctypes.c_char_p,PI,PI,PI,PD,PI,PD,PD,PI,PI];org.restype=None

def orthogonal_factors(packed,tauq,taup):
    matrix=np.array(packed,dtype='d');m,n=matrix.shape;size=min(m,n);results=[]
    for kind,rows,columns,count,storage,tau in [
            (b'Q',m,size,n,matrix[:,:size],tauq),(b'P',size,n,m,matrix[:size,:],taup)]:
        a=np.array(storage,dtype='d',order='F');values=np.array(tau,dtype='d')
        mi,ni,ki,lda,info=I(rows),I(columns),I(count),I(rows),I(0)
        work=np.zeros(1);length=I(-1)
        arguments=[kind,ctypes.byref(mi),ctypes.byref(ni),ctypes.byref(ki),a.ctypes.data_as(PD),ctypes.byref(lda),values.ctypes.data_as(PD)]
        org(*arguments,work.ctypes.data_as(PD),ctypes.byref(length),ctypes.byref(info),I(1))
        length=I(max(1,int(work[0])));work=np.zeros(length.value)
        org(*arguments,work.ctypes.data_as(PD),ctypes.byref(length),ctypes.byref(info),I(1))
        if info.value:raise ValueError(('DORGBR',kind,info.value))
        results.append(a.tolist())
    return {'leftOrthogonal':results[0],'rightOrthogonalTranspose':results[1]}

def zero_sign_reflectors():
    result=[]
    for alpha in [0.,-0.]:
        for tail in [[2.],[-2.],[2.,3.],[0.],[-0.],[0.,2.],[-0.,2.]]:
            for stride in [1,2,5]:
                a=np.zeros(1+len(tail)*stride);a[0]=alpha;a[stride::stride]=tail
                ni,inc,tau=I(len(tail)+1),I(stride),D(0)
                fg(ctypes.byref(ni),a.ctypes.data_as(PD),ctypes.cast(a.ctypes.data+8*stride,PD),ctypes.byref(inc),ctypes.byref(tau))
                result.append({'alpha':alpha,'tail':tail,'increment':stride,'expectedAlpha':float(a[0]),
                    'expectedTau':tau.value,'expectedTail':a[stride::stride].tolist()})
    return result

def factor(matrix):
    a = np.array(matrix,dtype='d',order='F'); rows,columns=a.shape; size=min(a.shape)
    diagonal=np.zeros(size);off=np.zeros(max(size-1,0));tq=np.zeros(size);tp=np.zeros(size);operations=[]
    def ptr(row,column):return ctypes.cast(a.ctypes.data+8*(row+column*rows),PD)
    def reflector(row,column,vertical):
        n=rows-row if vertical else columns-column;inc=1 if vertical else rows
        tail=a[row+1:,column].copy()if vertical else a[row,column+1:].copy()
        tailptr=ptr(min(row+1,rows-1),column)if vertical else ptr(row,min(column+1,columns-1))
        alpha=float(a[row,column]);native_norm=norm(len(tail),tailptr,inc)if len(tail)else 0.
        ni,inci,tau=I(n),I(inc),D(0)
        fg(ctypes.byref(ni),ptr(row,column),tailptr,ctypes.byref(inci),ctypes.byref(tau))
        operations.append({'kind':'reflector','n':n,'increment':inc,'alpha':alpha,'tail':tail.tolist(),
            'expectedNorm':native_norm,'expectedAlpha':float(a[row,column]),'expectedTau':tau.value,
            'expectedTail':(a[row+1:,column]if vertical else a[row,column+1:]).tolist()})
        return tau.value
    def apply(row,column,vrow,vcolumn,vertical,tau):
        m,n=rows-row,columns-column;inc=1 if vertical else rows
        vector=(a[vrow:,vcolumn]if vertical else a[vrow,vcolumn:]).copy()
        before=a[row:,column:].copy();mi,ni,inci,lda=I(m),I(n),I(inc),I(rows);td=D(tau);work=np.zeros(max(m,n,1))
        rf(b'L'if vertical else b'R',ctypes.byref(mi),ctypes.byref(ni),ptr(vrow,vcolumn),ctypes.byref(inci),ctypes.byref(td),ptr(row,column),ctypes.byref(lda),work.ctypes.data_as(PD),I(1))
        operations.append({'kind':'apply','side':'L'if vertical else 'R','m':m,'n':n,'lda':rows,
            'increment':inc,'vector':vector.tolist(),'tau':tau,'initial':before.tolist(),'expected':a[row:,column:].tolist()})
    if rows>=columns:
        for i in range(size):
            tq[i]=reflector(i,i,True);diagonal[i]=a[i,i];a[i,i]=1.
            if i<columns-1:apply(i,i+1,i,i,True,tq[i])
            a[i,i]=diagonal[i]
            if i<columns-1:
                tp[i]=reflector(i,i+1,False);off[i]=a[i,i+1];a[i,i+1]=1.
                apply(i+1,i+1,i,i+1,False,tp[i]);a[i,i+1]=off[i]
    else:
        for i in range(size):
            tp[i]=reflector(i,i,False);diagonal[i]=a[i,i];a[i,i]=1.
            if i<rows-1:apply(i+1,i,i,i,False,tp[i])
            a[i,i]=diagonal[i]
            if i<rows-1:
                tq[i]=reflector(i+1,i,True);off[i]=a[i+1,i];a[i+1,i]=1.
                apply(i+1,i+1,i+1,i,True,tq[i]);a[i+1,i]=off[i]
    return {'packed':a.tolist(),'diagonal':diagonal.tolist(),'offdiagonal':off.tolist(),'tauq':tq.tolist(),'taup':tp.tolist(),'operations':operations}

def main():
    manifest=json.loads((directory/'manifest.json').read_text());cases=[]
    input_hashes={entry['path']:hashlib.sha256((ROOT/entry['path']).read_bytes()).hexdigest()for entry in manifest}
    metadata={'generatorSha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'nativeBinding':'Accelerate $NEWLAPACK DLARFG/DLARF/DORGBR; cblas_dnrm2 with original increment',
        'numpy':np.__version__,'platform':platform.platform(),'inputHashes':input_hashes}
    if destination.exists()and json.loads(destination.read_text())['metadata']==metadata:
        print('Reusing',destination);return
    for entry in manifest:
        source=ROOT/entry['path'];native=json.loads(source.read_text());result=factor(native['triangular'])
        matches={field:bool(np.array_equal(result[field],native[target])) for field,target in
                 [('packed','bidiagonalPacked'),('diagonal','diagonal'),('offdiagonal','offdiagonal'),('tauq','tauq'),('taup','taup')]}
        cases.append({'id':entry['id'],'sourcePath':entry['path'],'sourceSha256':hashlib.sha256(source.read_bytes()).hexdigest(),
                      'input':native['triangular'],'nativeWholeReductionExact':matches,**result,
                      **orthogonal_factors(result['packed'],result['tauq'],result['taup'])})
    if any(hashlib.sha256((ROOT/path).read_bytes()).hexdigest()!=sha for path,sha in input_hashes.items()):
        raise ValueError('Input artifact changed during native capture')
    destination.write_text(json.dumps({'metadata':metadata,'cases':cases,'zeroSignReflectors':zero_sign_reflectors()},separators=(',',':'))+'\n')
    print('Captured',len(cases),'native DGEBD2 compositions;',sum(all(c['nativeWholeReductionExact'].values())for c in cases),'exact whole reductions;',sum(len(c['operations'])for c in cases),'operations')

if __name__=='__main__':main()

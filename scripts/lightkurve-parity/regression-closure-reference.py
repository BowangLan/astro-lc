"""Capture native SFF regression boundaries per cached configuration, without downloads.

Each exported array result is checked against the existing unchanged oracle.
Captures native coefficient masks, normal/target, coefficients and model so the
actual TypeScript kernels can be challenged at separate boundaries.
"""
import argparse, gzip, hashlib, json, warnings
from pathlib import Path
import numpy as np
import lightkurve as lk
from astropy import units as u
from astropy.time import Time
from lightkurve.correctors.regressioncorrector import RegressionCorrector
from reference import ROOT, clean, write_json


def numeric_hash(values):
    a=np.asarray(values,dtype='<f8').ravel().copy();a[a==0]=0;a[np.isnan(a)]=np.nan
    return {'length':len(a),'sha256':hashlib.sha256(a.tobytes()).hexdigest()}


def plain(value):
    if isinstance(value,np.ndarray): return plain(np.asarray(value).tolist())
    if isinstance(value,dict): return {k:plain(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)): return [plain(v) for v in value]
    return value


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache',type=Path,default=ROOT/'.cache/lightkurve-parity')
    p.add_argument('--case',action='append',default=[])
    p.add_argument('--limit',type=int)
    a=p.parse_args()
    cache=a.cache
    manifest=json.loads((cache/'sff-prestage-audit/manifest.json').read_text())
    index=json.loads((cache/'workflows/reference-index.json').read_text())
    directory=cache/'regression-closure-native';directory.mkdir(exist_ok=True)
    original_fit=RegressionCorrector._fit_coefficients
    original_solve=np.linalg.solve
    cases=[];shared={};current={}
    def solve(normal,target):
        result=original_solve(normal,target)
        current['normal']=np.asarray(normal).copy();current['target']=np.asarray(target).copy();current['solveCoefficients']=np.asarray(result).copy()
        if 'firstNormal' not in current:
            current['firstNormal']=np.asarray(normal).copy();current['firstTarget']=np.asarray(target).copy();current['firstCoefficients']=np.asarray(result).copy()
        return result
    def fit(self,*args,**kwargs):
        mask=kwargs.get('cadence_mask',args[0] if args else None)
        if mask is None:mask=np.ones(len(self.lc),bool)
        current['coefficientMask']=np.asarray(mask).copy()
        if 'firstCoefficientMask' not in current:current['firstCoefficientMask']=np.asarray(mask).copy()
        result=original_fit(self,*args,**kwargs)
        current.setdefault('iterations',[]).append({'mask':numeric_hash(mask),'coefficients':numeric_hash(result[0]),'coefficientValues':np.asarray(result[0])})
        return result
    RegressionCorrector._fit_coefficients=fit;np.linalg.solve=solve
    try:
        for item in manifest:
            if a.case and item['id'] not in a.case:continue
            if a.limit is not None and len(cases)>=a.limit:break
            path=directory/(item['id']+'.json.gz')
            if path.exists():
                try:
                    with gzip.open(path,'rt') as stream:
                        cached=json.load(stream)
                    if cached.get('schemaVersion')!=3:path.unlink()
                except Exception: path.unlink()
            if not path.exists():
                data=json.loads(Path(item['inputPath']).read_text())
                storage=np.float32 if data['fluxStorage']=='float32' else np.float64
                estorage=np.float32 if data['errorStorage']=='float32' else np.float64
                unit=u.Unit(data['unit'])
                lc=lk.LightCurve(time=Time(np.asarray(data['time']),format='bkjd',scale='tdb'),
                    flux=np.asarray(data['flux'],dtype=storage)*unit,
                    flux_err=np.asarray(data['fluxError'],dtype=estorage)*unit,
                    centroid_col=np.asarray(data['centroidCol'],float)*u.pixel,
                    centroid_row=np.asarray(data['centroidRow'],float)*u.pixel)
                np.random.seed(item['config'].get('randomSeed') if item['config'].get('randomSeed') is not None else 42)
                current.clear()
                corrector=lc.to_corrector('sff'); result=corrector.correct(**item['options'])
                oracle=json.loads((cache/'references'/(index['cases'][item['id']]+'.json')).read_text())
                expected=np.asarray(oracle['flux'],float)
                actual=result.flux.value
                if actual.shape!=expected.shape or not np.all((actual==expected)|(np.isnan(actual)&np.isnan(expected))):
                    raise ValueError(f"Native reconstruction drift: {item['id']} shape {actual.shape}/{expected.shape}, max {np.nanmax(abs(actual-expected))}")
                for field,values in [('normalizedFlux',corrector.lc.flux.value),('normalizedErrors',corrector.lc.flux_err.value)]:
                    if numeric_hash(values)!=item['expected'][field]:raise ValueError(f'Input stage drift {item["id"]}/{field}')
                native_design=corrector.dmc.X
                native_uncentered=np.asarray(native_design.dot(corrector.coefficients))
                sparse_storage=None
                if hasattr(native_design,'toarray'):
                    sparse_storage={'format':native_design.format,'indices':native_design.indices,'indptr':native_design.indptr,'data':native_design.data,'sorted':bool(native_design.has_sorted_indices)}
                    X=native_design.toarray()
                else:X=native_design
                components=[];offset=0
                for dm in corrector.dmc.matrices:
                    design=dm.X;count=design.shape[1]
                    components.append({'name':dm.name,'columnStart':offset,'columnCount':count,
                        'format':getattr(design,'format','dense'),
                        'columnMajor':False if hasattr(design,'format') else bool(design.flags.f_contiguous),
                        'model':np.asarray(design.dot(corrector.coefficients[offset:offset+count]))})
                    offset+=count
                oracle_path=cache/'references'/(index['cases'][item['id']]+'.json')
                output={'schemaVersion':3,'previousTraceSchemaVersion':2,'id':item['id'],'config':item['config'],'options':item['options'],
                    'matrixSha256':index['matrixSha256'],'inputSha256':hashlib.sha256(Path(item['inputPath']).read_bytes()).hexdigest(),
                    'referenceSha256':hashlib.sha256(oracle_path.read_bytes()).hexdigest(),
                    'exporterSha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    'time':corrector.lc.time.value,'columns':X.T,'flux':corrector.lc.flux.value,
                    'errors':corrector.lc.flux_err.value,'fluxStorage':corrector.lc.flux.dtype.name,
                    'errorStorage':corrector.lc.flux_err.dtype.name,'priorMu':corrector.dmc.prior_mu,
                    'priorSigma':corrector.dmc.prior_sigma,'normal':current['normal'],'target':current['target'],
                    'coefficientMask':current['coefficientMask'],'iterations':current['iterations'],
                    'firstFit':{'normal':current['firstNormal'],'target':current['firstTarget'],
                        'coefficients':current['firstCoefficients'],'coefficientMask':current['firstCoefficientMask']},
                    'coefficients':np.asarray(corrector.coefficients),'nativeModel':corrector.model_lc.flux.value,
                    'nativeUncenteredModel':native_uncentered,'nativeSparseStorage':sparse_storage,'nativeFlux':result.flux.value,
                    'rawMean':lc.flux.mean().value,'nativeTrend':corrector.diagnostic_lightcurves['spline'].flux.value,
                    'finalFitMask':corrector.cadence_mask & ~corrector.outlier_mask,
                    'nativeArrayOracleExact':True,'designFlags':{'c':bool(X.flags.c_contiguous),'f':bool(X.flags.f_contiguous)}}
                output['components']=components
                encoded=json.dumps(clean(plain(output)),separators=(',',':'),allow_nan=False)
                temporary=path.with_suffix('.partial')
                with gzip.open(temporary,'wt') as stream:stream.write(encoded)
                temporary.replace(path)
            cases.append({'id':item['id'],'path':str(path.resolve())})
            if len(cases)%50==0:print('Native regression cases',len(cases),flush=True)
    finally:
        RegressionCorrector._fit_coefficients=original_fit;np.linalg.solve=original_solve
    write_json(directory/'manifest.json',cases)
    print('Native regression cases captured/reused',len(cases),flush=True)

if __name__=='__main__':
    with warnings.catch_warnings():
        warnings.simplefilter('ignore');main()

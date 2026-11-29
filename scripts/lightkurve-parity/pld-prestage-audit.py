"""Audit raw PLD stages and PCA inputs for every native-success cached config.

The TypeScript runner instruments temporary source clones, records actual PCA
input/centering values, then injects native PCA outputs to isolate subsequent
polynomial stages from backend basis differences. Production files are untouched.
"""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import lightkurve as lk
import numpy as np
from lightkurve.correctors.designmatrix import DesignMatrix
from lightkurve.correctors.regressioncorrector import RegressionCorrector

from reference import ROOT, resolve_mask, write_json


def numeric_hash(values):
    array = np.asarray(values, dtype='<f8').ravel().copy()
    array[array == 0] = 0
    array[np.isnan(array)] = np.nan
    return {'length':len(array),'sha256':hashlib.sha256(array.tobytes()).hexdigest()}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache',type=Path,default=ROOT/'.cache/lightkurve-parity')
    args=parser.parse_args()
    plan=json.loads((args.cache/'workflows/plan.json').read_text())
    index=json.loads((args.cache/'workflows/reference-index.json').read_text())
    sources={s['id']:s for s in plan['sources']}
    directory=args.cache/'pld-prestage-audit';directory.mkdir(exist_ok=True)
    original_pca=DesignMatrix.pca;original_correct=RegressionCorrector.correct
    stages=[];cases=[];source_files={}

    def capture_pca(self,nterms=6,n_iter=10):
        matrix=self.values
        center=matrix.sum(axis=0)/len(matrix)
        result=original_pca(self,nterms,n_iter)
        stages.append({'name':self.name,'storage':matrix.dtype.name,
            'input':numeric_hash(matrix.T),'center':numeric_hash(center),
            'vectors':result.values.T})
        return result

    def capture_correct(self,design_matrix_collection,**_kwargs):
        self.design_matrix_collection=design_matrix_collection
        trend=self.lc.copy();trend.flux=self.lc.flux*0
        self.diagnostic_lightcurves={'spline':trend}
        return self.lc.copy()

    DesignMatrix.pca=capture_pca;RegressionCorrector.correct=capture_correct
    try:
        for case in plan['cases']:
            config=case['config']
            if config['method']!='pld' or not case['available']:continue
            key=index['cases'][case['id']]
            if json.loads((args.cache/'references'/(key+'.json')).read_text()).get('error'):continue
            source=sources[case['dataset']]
            tpf=lk.read(source['path'],quality_bitmask=0)
            if source['id'] not in source_files:
                input_path=directory/(source['id']+'-input.json')
                write_json(input_path,{'mission':source['mission'],'time':tpf.time.value,
                    'width':tpf.shape[2],'height':tpf.shape[1],
                    'values':tpf.flux.value.ravel(),'errors':tpf.flux_err.value.ravel(),
                    'valueStorage':tpf.flux.dtype.name,'errorStorage':tpf.flux_err.dtype.name,
                    'pipelineMask':tpf.pipeline_mask.ravel(),'quality':tpf.quality})
                source_files[source['id']]=str(input_path.resolve())
            np.random.seed(config.get('randomSeed') if config.get('randomSeed') is not None else 42)
            aperture=resolve_mask(tpf,config['apertureMask'],config.get('customPixels'))
            corrector=tpf.to_corrector('pld',aperture_mask=aperture)
            raw_lc=tpf.to_lightcurve(aperture_mask=aperture)
            retained=np.flatnonzero(~(np.isnan(raw_lc.flux.value)|np.isnan(raw_lc.flux_err.value)))
            options={key:config[source_key] for source_key,key in {
                'pldOrder':'pld_order','pcaComponents':'pca_components','splineNKnots':'spline_n_knots',
                'splineDegree':'spline_degree','normalizeBackgroundPixels':'normalize_background_pixels',
                'restoreTrend':'restore_trend','sparse':'sparse','sigma':'sigma','niters':'niters',
                'propagateErrors':'propagate_errors'}.items()}
            if config['pldApertureMask']!='auto':
                options['pld_aperture_mask']=resolve_mask(tpf,config['pldApertureMask'],config.get('pldCustomPixels'),pld=True)
            options['background_aperture_mask']=resolve_mask(tpf,config['backgroundApertureMask'],config.get('backgroundCustomPixels'),pld=True)
            if config['cadenceMask']=='unflagged':options['cadence_mask']=tpf.quality==0
            stages.clear()
            corrector.correct(**options)
            spline=next(dm for dm in corrector.dmc.matrices if dm.name=='spline')
            spline_values=spline.X.toarray() if hasattr(spline.X,'toarray') else spline.X
            design=corrector.dmc.X.toarray() if hasattr(corrector.dmc.X,'toarray') else corrector.dmc.X
            expected={'time':numeric_hash(corrector.lc.time.value),'rawFlux':numeric_hash(corrector.lc.flux.value),
                'rawErrors':numeric_hash(corrector.lc.flux_err.value),'retained':numeric_hash(retained),
                'aperture':numeric_hash(np.flatnonzero(corrector.aperture_mask)),
                'pldPixels':numeric_hash(np.flatnonzero(corrector.pld_aperture_mask)),
                'backgroundPixels':numeric_hash(np.flatnonzero(corrector.background_aperture_mask)),
                'spline':numeric_hash(spline_values.T),'priors':numeric_hash(corrector.dmc.prior_sigma),
                'design':numeric_hash(design.T)}
            path=directory/(case['id']+'.json')
            write_json(path,{'id':case['id'],'config':config,'inputPath':source_files[source['id']],
                'expected':expected,'stages':list(stages)})
            cases.append(str(path.resolve()))
            if len(cases)%50==0:print('Native PLD prefit cases',len(cases),flush=True)
    finally:
        DesignMatrix.pca=original_pca;RegressionCorrector.correct=original_correct
    manifest=directory/'manifest.json';write_json(manifest,cases)
    subprocess.run(['bun','scripts/lightkurve-parity/pld-prestage-audit.ts',str(manifest)],cwd=ROOT,check=True)


if __name__=='__main__':main()

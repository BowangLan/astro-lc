"""Audit every native-success SFF configuration's pre-regression stages offline.

Only RegressionCorrector.correct is replaced with a capture that skips fitting;
Lightkurve still computes the real normalizer, windows, basis and priors. Large
matrices are reduced to exact canonical float64 hashes rather than saved.
"""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import lightkurve as lk
import numpy as np
from lightkurve.correctors.regressioncorrector import RegressionCorrector

from reference import ROOT, resolve_mask, write_json


def numeric_hash(values):
    array = np.asarray(values, dtype='<f8').ravel().copy()
    array[array == 0] = 0
    array[np.isnan(array)] = np.nan
    return {'length': len(array), 'sha256': hashlib.sha256(array.tobytes()).hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, default=ROOT / '.cache/lightkurve-parity')
    args = parser.parse_args()
    plan = json.loads((args.cache / 'workflows/plan.json').read_text())
    index = json.loads((args.cache / 'workflows/reference-index.json').read_text())
    sources = {source['id']: source for source in plan['sources']}
    directory = args.cache / 'sff-prestage-audit'
    directory.mkdir(exist_ok=True)
    inputs, cases = {}, []
    original = RegressionCorrector.correct

    def capture(self, design_matrix_collection, **_kwargs):
        self.design_matrix_collection = design_matrix_collection
        trend = self.lc.copy()
        trend.flux = self.lc.flux * 0
        self.diagnostic_lightcurves = {'spline': trend}
        return self.lc.copy()

    RegressionCorrector.correct = capture
    try:
        for case in plan['cases']:
            if case['config']['method'] != 'sff' or not case['available']:
                continue
            reference_path = args.cache / 'references' / (index['cases'][case['id']] + '.json')
            if json.loads(reference_path.read_text()).get('error'):
                continue
            config = case['config']
            source = sources[case['dataset']]
            key = hashlib.sha256(json.dumps([source['sha256'], {key: config.get(key) for key in
                ['inputSource','seriesName','apertureMask','customPixels','fluxMethod','centroidMethod']}],sort_keys=True).encode()).hexdigest()
            if key not in inputs:
                obs = lk.read(source['path'], quality_bitmask=0, **({'flux_column': config['seriesName'].lower()}
                    if config['inputSource'] == 'series' else {}))
                if config['inputSource'] == 'tpf':
                    mask = resolve_mask(obs, config['apertureMask'], config.get('customPixels'))
                    lc = obs.to_lightcurve(aperture_mask=mask, flux_method=config['fluxMethod'],
                                          centroid_method=config['centroidMethod'])
                else:
                    lc = obs
                input_path = directory / (key + '.json')
                write_json(input_path, {'time': lc.time.value,'flux': lc.flux.value,
                    'fluxError': lc.flux_err.value,'fluxStorage': lc.flux.dtype.name,
                    'errorStorage':lc.flux_err.dtype.name,'centroidCol': lc.centroid_col.value,
                    'centroidRow': lc.centroid_row.value,'unit': str(lc.flux.unit)})
                inputs[key] = (lc, str(input_path.resolve()))
            lc, input_path = inputs[key]
            options = {key: config[source_key] for source_key,key in {
                'windows':'windows','bins':'bins','timescale':'timescale','degree':'degree',
                'breakindex':'breakindex','restoreTrend':'restore_trend','sparse':'sparse',
                'sigma':'sigma','niters':'niters','propagateErrors':'propagate_errors',
            }.items()}
            if config['cadenceMask'] == 'unflagged': options['cadence_mask'] = np.asarray(lc.quality) == 0
            corrector = lc.to_corrector('sff')
            corrector.correct(**options)
            design = corrector.dmc.X
            if hasattr(design,'toarray'):design=design.toarray()
            values = {'time':corrector.lc.time.value,'normalizedFlux':corrector.lc.flux.value,
                'normalizedErrors':corrector.lc.flux_err.value,'arclength':corrector.arclength,
                'windowPoints':corrector.window_points,'designMatrix':design.T,
                'priorMu':corrector.dmc.prior_mu,'priorSigma':corrector.dmc.prior_sigma}
            cases.append({'id':case['id'],'config':config,'inputPath':input_path,'options':options,
                          'expected':{field:numeric_hash(value) for field,value in values.items()}})
            if len(cases)%50==0:print('Native prefit cases',len(cases),flush=True)
    finally:
        RegressionCorrector.correct = original
    manifest = directory / 'manifest.json'
    write_json(manifest,cases)
    subprocess.run(['bun','scripts/lightkurve-parity/sff-prestage-audit.ts',str(manifest)],cwd=ROOT,check=True)


if __name__ == '__main__':main()

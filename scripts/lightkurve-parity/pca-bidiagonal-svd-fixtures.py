"""Reuse saved native leaves for durable exact small-SVD tests, without native calls."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
actual_path = ROOT / '.cache/lightkurve-parity/pca-general-svd/leaves.json'
independent_path = ROOT / '.cache/lightkurve-parity/bdsqr-independent-newlapack-native.json'
actual = json.loads(actual_path.read_text())
independent = json.loads(independent_path.read_text())
alignment_path = ROOT / '.cache/lightkurve-parity/pca-general-svd/bidiagonal-alignment-native.json'
alignment = json.loads(alignment_path.read_text())
cases = [{'id': 'actual-' + row['id'][:12], 'uplo': row['uplo'], 'd': row['diagonal'],
          'e': row['offdiagonal'], 'expected': {'diagonal': row['expectedDiagonal'],
          'left': row['expectedU'], 'rightTranspose': row['expectedVt']}} for row in actual['cases']]
selected = ['normal-3-0-U', 'normal-5-0-L', 'positive-18-1-U', 'graded-25-1-L',
            'split-17-0-U', 'repeated-18-0-U', 'repeated-5-0-L', 'graded-1-0-U',
            'zero-18-0-U', 'rank-deficient-5-0-L', 'binary-scaled-18-1-U', 'mixed-scale-25-0-L']
for row in independent['cases']:
    if row['id'] in selected:
        cases.append({'id': row['id'], 'uplo': row['uplo'], 'd': row['d'], 'e': row['e'],
                      'expected': row['expectedSmallDivideConquer']})
selected_alignment = {'independent:normal-3-0-U', 'independent:normal-4-0-U',
                      'independent:normal-5-0-L', 'independent:positive-18-1-U',
                      'independent:graded-25-1-L', 'independent:zero-18-0-U',
                      'independent:negative-zero-1-U-normal-offdiagonal',
                      'independent:negative-zero-2-U-normal-offdiagonal'}
bases = {row['id']:row for row in alignment['bases']}
for row in alignment['results']:
    if row['id'] not in selected_alignment:continue
    base=bases[row['id']]
    cases.append({'id': row['id']+f"-L{row['leftAlignment']}-R{row['rightAlignment']}-D{row['leftLeadingDimension']}",
        'uplo':base['uplo'],'d':base['d'],'e':base['e'],
        'layout':{key:row[key]for key in['leftAlignment','rightAlignment','leftLeadingDimension']},
        'expected':{key:row[key]for key in['diagonal','left','rightTranspose']}})
payload = {'metadata': {'generatorSha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
           'nativeBinding': independent['metadata']['nativeBinding'],
           'referenceHashes': {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                               for path in [actual_path, independent_path, alignment_path]}}, 'cases': cases}
path = ROOT / 'apps/web/tests/fixtures/pca-bidiagonal-svd-reference.json'
path.write_text(json.dumps(payload, separators=(',', ':')) + '\n')
print('Reused', len(cases), 'native SVD fixtures')

"""Build strict DGEBD2/DORGBR fixtures from saved native controls only."""
import hashlib
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
actual_path=ROOT/'.cache/lightkurve-parity/pca-general-svd/bidiagonal-native-operations.json'
independent_path=ROOT/'.cache/lightkurve-parity/pca-general-svd/bidiagonal-independent-native.json'
actual=json.loads(actual_path.read_text());independent=json.loads(independent_path.read_text())
fields=['input','packed','diagonal','offdiagonal','tauq','taup','leftOrthogonal','rightOrthogonalTranspose']
cases=[{'id':'actual-'+row['id'][:12],**{key:row[key]for key in fields}}for row in actual['cases']]
selected=['normal-5-8-0','positive-18-18-1','triangular-5-50-0','zero-4-3-0',
          'rank-deficient-25-18-0','binary-scaled-18-512-0','mixed-scale-50-25-0','normal-512-5-0']
cases.extend({'id':row['id'],**{key:row[key]for key in fields}}for row in independent['cases']if row['id']in selected)
payload={'metadata':{'generatorSha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
         'nativeBinding':'Accelerate $NEWLAPACK DGEBRD/DORGBR/DLARFG',
         'referenceHashes':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()for p in[actual_path,independent_path]}},
         'cases':cases,'zeroSignReflectors':actual['zeroSignReflectors']}
(ROOT/'apps/web/tests/fixtures/pca-bidiagonal-factor-reference.json').write_text(json.dumps(payload,separators=(',',':'))+'\n')
print('Reused',len(cases),'native bidiagonal factor fixtures and',len(actual['zeroSignReflectors']),'signed-zero reflectors')

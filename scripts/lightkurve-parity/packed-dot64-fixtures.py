"""Build strict compact DDOT64 fixtures by reusing saved native values."""
import hashlib,json
from pathlib import Path
root=Path(__file__).resolve().parents[2]
path=root/'.cache/lightkurve-parity/packed-dot-alignment-native.json';reference=json.loads(path.read_text())
expected={r['id']:r['expected']for r in reference['results']if r['leftOffset']==0 and r['rightOffset']==0 and r['rightAlignment16']==0}
cases=[{'id':r['id'],'left':r['a'],'right':r['b'],'expected':expected[r['id']]}for r in reference['bases']if len(r['a'])==64]
metadata={'nativeReferenceSha256':hashlib.sha256(path.read_bytes()).hexdigest(),'generatorSha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'nativeMetadata':reference['metadata']}
(root/'apps/web/tests/fixtures/packed-dot64-reference.json').write_text(json.dumps({'metadata':metadata,'cases':cases},separators=(',',':'))+'\n')
print('Reused native reference for',len(cases),'strict packed64 fixtures')

"""Native same-values DDOT alignment controls; astronomy inputs are not accessed."""
import ctypes,ctypes.util,hashlib,json,platform,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent))
from reference import ROOT,write_json
import numpy as np

def main():
 path=ROOT/'.cache/lightkurve-parity/packed-dot-alignment-native.json'
 metadata={'seed':0x444F54414C49474E,'generatorSha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
           'numpy':np.__version__,'platform':platform.platform(),'library':ctypes.util.find_library('Accelerate')}
 if path.exists()and json.loads(path.read_text()).get('metadata')==metadata:
  print('Reused native DDOT alignment controls');return
 library=ctypes.CDLL(metadata['library']);P=ctypes.POINTER(ctypes.c_double)
 dot=library.cblas_ddot;dot.argtypes=[ctypes.c_int,P,ctypes.c_int,P,ctypes.c_int];dot.restype=ctypes.c_double
 rng=np.random.default_rng(metadata['seed']);bases=[];results=[]
 for width in [64,128]:
  for group in ['normal','positive','cancellation','scaled']:
   for trial in range(8):
    a,b=rng.normal(size=(2,width))
    if group=='positive':a,b=np.abs(a),np.abs(b)
    elif group=='cancellation':a=1e8+a*1e-5;b=np.tile([1.,-1.],width//2)+b*1e-12
    elif group=='scaled':a=np.ldexp(a,rng.integers(-200,201,size=width));b=np.ldexp(b,rng.integers(-200,201,size=width))
    identity=f'{group}-{width}-{trial}';bases.append({'id':identity,'a':a,'b':b})
    left=np.empty(width+8);right=np.empty(width+8)
    for ao in range(8):
     av=left[ao:ao+width];av[:]=a
     for bo in range(8):
      bv=right[bo:bo+width];bv[:]=b
      expected=dot(width,av.ctypes.data_as(P),1,bv.ctypes.data_as(P),1)
      results.append({'id':identity,'leftOffset':ao,'rightOffset':bo,
                      'leftAlignment16':int(av.ctypes.data%16),'rightAlignment16':int(bv.ctypes.data%16),
                      'leftAlignment64':int(av.ctypes.data%64),'rightAlignment64':int(bv.ctypes.data%64),'expected':expected})
 write_json(path,{'metadata':metadata,'bases':bases,'results':results})
 print('Captured',len(bases),'same-value pairs across',len(results),'offset combinations')
if __name__=='__main__':main()

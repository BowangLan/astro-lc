"""Read-only native DDOT arithmetic inspection. Capstone is an ephemeral tool dependency."""
import ctypes,ctypes.util,sys
sys.path.insert(0,'/tmp/astro-lc-ddot-capstone')
from capstone import Cs,CS_ARCH_ARM64,CS_MODE_LITTLE_ENDIAN
class DlInfo(ctypes.Structure):
 _fields_=[('filename',ctypes.c_char_p),('base',ctypes.c_void_p),('name',ctypes.c_char_p),('address',ctypes.c_void_p)]
lib=ctypes.CDLL(ctypes.util.find_library('Accelerate'));P=ctypes.POINTER(ctypes.c_double)
fn=lib.cblas_ddot;fn.argtypes=[ctypes.c_int,P,ctypes.c_int,P,ctypes.c_int];fn.restype=ctypes.c_double
x=(ctypes.c_double*64)(*range(64));fn(64,x,1,x,1)
system=ctypes.CDLL(None);dladdr=system.dladdr;dladdr.argtypes=[ctypes.c_void_p,ctypes.POINTER(DlInfo)];dladdr.restype=ctypes.c_int
md=Cs(CS_ARCH_ARM64,CS_MODE_LITTLE_ENDIAN)
def describe(address):
 info=DlInfo();dladdr(address,ctypes.byref(info));return {'address':hex(address),'image':info.filename.decode()if info.filename else None,'symbol':info.name.decode()if info.name else None,'symbolAddress':hex(info.address)if info.address else None}
def dump(address,length=512):
 print(describe(address))
 for ins in md.disasm(ctypes.string_at(address,length),address):print(f'{ins.address:#x}\t{ins.mnemonic}\t{ins.op_str}')
address=ctypes.cast(fn,ctypes.c_void_p).value
if len(sys.argv)>1:address=int(sys.argv[1],16)
dump(address,int(sys.argv[2])if len(sys.argv)>2 else 512)

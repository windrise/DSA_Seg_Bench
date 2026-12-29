"""Build input-bound motion cache. Standalone or called by run_v6.py."""
from pathlib import Path
import sys,hashlib,tempfile
from concurrent.futures import ThreadPoolExecutor
from track import *
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from project_config import require_field
from v51.run_v51 import INPUT_ZIP,load_dsa_sequence
from v51.dsa_v5_guard import load,geometry,check

def dataset():
    a,names=load_dsa_sequence(INPUT_ZIP)
    check(a.shape==(63,512,512) and np.array_equal(a,a.astype('uint8')),'expected original sequence')
    a=a.astype('uint8')
    check(hashlib.sha256(a.tobytes()).hexdigest()==require_field('frames_sha256'),'sequence changed')
    rows,p,m=load(ROOT/'outputs_v51',5)
    geometry(rows,p,m)
    check(len(p)==174 and m.sum()==4892,'V5.1 baseline mismatch')
    return a,rows,p,m

def compute(a):
    # Use a new private cache for this invocation only.
    tasks=edges()
    def one(ij):
        return ij,pair((a[ij[0]],a[ij[1]]))
    with ThreadPoolExecutor(3) as pool:
        flows=dict(pool.map(one,tasks))
    print('Motion pairs',len(flows),flush=True)
    return lambda i,j:flows[(i,j)]

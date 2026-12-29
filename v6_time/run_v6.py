"""From the root, run python3 v6_time/run_v6.py to recompute everything."""
from prepare import *
from evaluate6 import *
from cine import export_frames
import time
def main():
    a,rows,p,m=dataset()
    out=ROOT/'outputs_v6_time'
    if out.exists():out=ROOT/('outputs_v6_time_'+str(time.time_ns()))
    stage=Path(tempfile.mkdtemp(prefix='.v6-time-',dir=ROOT))
    get=compute(a)
    obs=observe(a,p,rows,m,get)
    write(stage,a,rows,p,m,obs)
    export_frames(stage,a,obs,get)
    _,base_r,base_p,base_m=dataset()
    records=json.loads((stage/'temporal_branches.json').read_text())
    validate(records,base_r,base_p,base_m)
    check(not out.exists(),'output collision')
    stage.rename(out)
    print('V6 published',out)
if __name__=='__main__':main()

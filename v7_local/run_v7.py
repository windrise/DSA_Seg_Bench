"""From project root: python3 v7_local/run_v7.py. Does not modify V4, V5.1 or V6."""
from pathlib import Path
import sys,ast,time,tempfile
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'v6_time'))
from prepare import dataset,compute
from v51 import dsa_v5_guard as guard
from bundle7 import *

from project_config import require_field
def previous_samples():
    return require_field('tracks')
def main():
    v6=ROOT/'outputs_v6_time'
    summary=json.loads((v6/'summary.json').read_text())
    need(summary['signature']==require_field('v6_signature'),'unexpected V6')
    a,rows,p,m=dataset()
    old=json.loads((v6/'temporal_branches.json').read_text())
    need(len(old)==len(p) and all(np.array_equal(p[r['id']],r['xy']) and int(rows[r['id']]['parent_branch_id'])==r['p'] for r in old),'changed V6 geometry')
    stage=Path(tempfile.mkdtemp(prefix='.tmp-v7-',dir=ROOT))
    target=ROOT/'outputs_v7'
    if target.exists():target=ROOT/('outputs_v7_'+str(time.time_ns()))
    get=compute(a)
    v4=guard.load(ROOT/'outputs_v4',4)
    obs,d,report=build(stage,a,rows,p,m,get,guard,previous_samples(),v4)
    for name in ('observed','connected_hypothesis'):
        folder=stage/name
        _,_,mask=guard.load(folder,7)
        confidence=np.load(ROOT/'outputs_v51/centerline_tree_confidence_1px.npy')
        valid=mask&obs[2]
        inherited=np.where(valid,confidence,0)
        need(np.all(np.isfinite(inherited)) and not np.any(inherited[~valid]),'invalid score map')
        np.save(folder/'baseline_display_on_retained_1px.npy',inherited)
    data=payload(a,p,obs,d,report,get)
    render(stage,data)
    need(not target.exists(),'output exists')
    stage.rename(target)
    print('PUBLISHED',target)
if __name__=='__main__':main()

"""Check the held-out centerline samples against the exported result, without rerunning the extraction."""
import csv,json
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
import sys
base=Path(sys.argv[1] if len(sys.argv)>1 else "outputs_v51")
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from project_config import require_field
track = require_field('tracks')
poly={k:np.asarray(v) for k,v in json.load(open(base/'edge_polylines_v5.json')).items()}
edges={e['branch_id']:e for e in csv.DictReader(open(base/'edges_table.csv')) if e['in_final_tree']=='True'}
tree=np.asarray(Image.open(base/'centerline_tree_mask_1px.png'))>127
idx=cKDTree(np.argwhere(tree)[:,::-1])
lookup=dict(T019='92',T153='94',T169='98')
out={}
for name,t0 in track.items():
    xy=np.array(t0)
    d=idx.query(xy)[0]
    same=[(k,v) for k,v in poly.items() if edges[k]['v4_branch_id']==lookup[name]]
    b,p=max(same,key=lambda z:int((cKDTree(z[1]).query(xy)[0]<=2).sum()))
    r,j=cKDTree(p).query(xy)
    out[name]=dict(id=b,N=len(xy),tree2=int(sum(d<=2)),own2=int(sum(r<=2)),own4=int(sum(r<=4)),body_miss=int(sum(r[8:-8]>2)),reversals=int(sum(np.diff(j)<0)),end_d=round(float(r[-1]),3))
    print(name,out[name])
    assert np.all(d<=2) and np.all(r<=4) and np.all(r[8:-8]<=2) and r[-1]<=2 and np.all(np.diff(j)>=0)
out['separation_px']=float(cKDTree(poly[out['T153']['id']]).query(poly[out['T169']['id']])[0].min())
assert out['separation_px']>1.42
for k in ('frame_stability','alt_margin'):
    print(k, sum(not e[k] for e in edges.values()),'missing values mapped to N/A')
print('OK, right branches distance',out['separation_px'])
print('source shape',tree.shape,'pixels',tree.sum())

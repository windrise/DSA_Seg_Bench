"""Local follow-up to V7 observed. Inputs and generated reports are private."""
import sys
import base64
import io
import json
import tempfile
import time
import hashlib
from pathlib import Path
import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT), str(ROOT/'v6_time'), str(ROOT/'v7_local')]
from graph7 import dump, save_graph
from checks7 import verify_samples
from profile7 import need
from forest import revise, audit
from junction import evaluate
from inlet import infer, alternatives, corridor
from offset import stress


def report(stage, a, old, base, preview, fine, inlet, arm, offsets):
    buf=io.BytesIO()
    Image.fromarray(a[52]).save(buf,format="PNG")
    def lines(g):
        return {k:q.tolist() for k,q in g[1].items()}
    paired=arm['paired']
    data=dict(img="data:image/png;base64,"+base64.b64encode(buf.getvalue()).decode(),
              old=lines(old),base=lines(base),new=lines(preview),fine=fine.tolist(),
              wall=inlet['wall'],up=offsets[0]['two_px'],outer=inlet['outer'],
              seam=inlet['seam'],extension=inlet['two_px'],b54support=arm['seam'][0],
              **{k:paired[k] for k in ('near','other','hit','total')})
    template=Path(__file__).with_name('view.html.in').read_text()
    need(template.count('__V8DATA__')==1,'Unexpected report template')
    html=template.replace('__V8DATA__',dump(data))
    path=stage/'DSA_V8_接点复核.html'
    path.write_text(html,encoding='utf-8')
    print('Report SHA256',hashlib.sha256(path.read_bytes()).hexdigest())


def build(stage,a,old,get,guard,refs):
    rows,p,m=old
    tests,records=infer(a,p,get)
    offsets=stress(a,p,get,tests,records)
    alt=alternatives(a,p,get)
    fine,arm=evaluate(a,p,get)
    need(tests['extend'],'No two-point candidate. Reassess before publishing.')
    need(all(all(r[w][1]>r[w][0] for w in ('near','other')) for r in arm['sweep']),
         'Unstable outgoing arm. Reassess before publishing.')
    summary={}
    results=[]
    for name,pv in [('observed',False),('candidate_only',True)]:
        d=stage/name
        graph=revise(old,pv)
        save_graph(d,graph)
        (d/'edge_polylines_v7.json').rename(d/'edge_polylines_v8.json')
        subpixel={k:(fine if k==54 else v).tolist() for k,v in graph[1].items()}
        file=d/'subpixel_v8.json'
        file.write_text(dump(subpixel))
        check=guard.load(d,8)
        fine2=np.array(json.loads(file.read_text())['54'])
        need(np.array_equal(fine,fine2),'Subpixel roundtrip')
        summary[name]=audit(old,check,fine2,pv)
        summary[name].update(verify_samples(refs,*check,guard.OLD_ENDS))
        results.append(check)
    candidates=[
        dict(child=70,upstream=53,wall_xy=tests['wall'],accepted=False,
             prefix_xy=corridor(p)[3:5][::-1].tolist(),reason='WALL_AND_MOTION_SENSITIVE'),
        dict(child=54,upstream=134,accepted=False,source=p[134][-1].tolist(),
             target=fine[0].tolist(),reason='WEAK_SEAM')]
    for k,obj in [('audit',summary),('candidate_links',candidates),('B54',arm),
                  ('B70',dict(main=tests,alternative_search=alt,offsets=offsets,profiles=records))]:
        (stage/(k+'.json')).write_text(dump(obj))
    print('B70',tests,offsets,alt)
    print('B54',arm['seam'],[arm['paired'][k] for k in ('near','other','hit','total')])
    print('Verified',summary)
    report(stage,a,old,*results,fine,tests,arm,offsets)


def main():
    from prepare import dataset,compute
    from v51 import dsa_v5_guard as guard
    from project_config import require_field
    a,_,_,_=dataset()
    old=guard.load(ROOT/'outputs_v7'/'observed',7)
    stage=Path(tempfile.mkdtemp(prefix='.tmp-v8-',dir=ROOT))
    build(stage,a,old,compute(a),guard,require_field('tracks'))
    target=ROOT/'outputs_v8'
    if target.exists():
        target=ROOT/('outputs_v8_'+str(time.time_ns()))
    need(not target.exists(),'Target exists')
    stage.rename(target)
    print('PUBLISHED',target)


if __name__=='__main__':
    main()

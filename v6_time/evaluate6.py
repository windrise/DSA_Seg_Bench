"""Publish the timing sidecar and viewer, keeping the original tree immutable."""
from pathlib import Path
import csv, hashlib, io, json, base64
import numpy as np
from PIL import Image
from robust import *
def require(x,m):
    if not x:raise ValueError(m)

def validate(records,rows,p,m):
    require(len(records)==len(rows) and {z['id'] for z in records}==set(rows),'edge identity')
    raster=np.zeros_like(m)
    for d in records:
        b=d['id']
        require(np.array_equal(d['xy'],p[b]) and int(rows[b]['parent_branch_id'])==d['p'],'geometry or parent changed')
        u=p[b]
        raster[u[:,1],u[:,0]]=True
        require(d['n']<=6 and d['votes']<=d['n'] and max(d['early'])<=d['n'],'denominator')
        require(d['series'][52] is None and len(d['series'])==63,'reference leakage')
        require(d['n']>=3 or d['state']=='不足','missing observation')
    require(np.array_equal(raster,m),'mask mismatch')

def summarize(records):
    near=[d for d in records if d['n']>=3]
    return dict(branches=len(records),states=dict(Counter(d['state'] for d in records)),
        flagged={d['id']:d['action'] for d in records if d['flag']},
        uncertain=dict(Counter(d['link'] for d in records if d['uncertain'])),
        priority=[d['id'] for d in records if d['decision']=='原连接降为待核'],
        favor=[d['id'] for d in records if d['decision']=='倾向原路径'],
        valid=len(near),passes=sum(d['votes']*4>=3*d['n'] for d in near),
        replay=[sum(d['early'][i]*4>=3*d['n'] for d in near) for i in [0,1]],
        observed_delays=sum('delays' in d for d in records))
def dump(o):
    return json.dumps(o,ensure_ascii=False,allow_nan=False,separators=(',',':'))
def write(stage,a,rows,p,m,obs):
    records,details=select(rows,p,obs)
    validate(records,rows,p,m)
    summary=summarize(records)
    summary['pixels']=int(m.sum())
    summary['changed_parents']=0
    summary['changed_points']=0
    summary['signature']=hashlib.sha256(dump(records).encode()).hexdigest()
    print(dump(summary))
    for key,obj in [('summary',summary),('temporal_branches',records),('frame_measurements',details),('motion_checks',obs[-1])]:
        (stage/(key+'.json')).write_text(dump(obj))
    with (stage/'temporal_review.csv').open('w',encoding='utf-8-sig',newline='') as f:
        keys=['id','p','alt','flag','uncertain','action','state','stable','votes','n','other','early','onset','link','linkStable','decision','why']
        w=csv.DictWriter(f,fieldnames=keys,extrasaction='ignore');w.writeheader();w.writerows(records)
    # Store original 8-bit intensities as a lossless PNG, only the browser draws overlays.
    buf=io.BytesIO();Image.fromarray(a[52]).save(buf,'PNG')
    content=dict(image='data:image/png;base64,'+base64.b64encode(buf.getvalue()).decode(),rows=records,time=52,stats=summary)
    tmpl=Path(__file__).with_name('panel.html.in').read_text()
    require(tmpl.count('__PAYLOAD__')==1,'unexpected template')
    html=tmpl.replace('__PAYLOAD__',dump(content).replace('</','<\\/'))
    (stage/'DSA_V6_时序复核.html').write_text(html)
    return records

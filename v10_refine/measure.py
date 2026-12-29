"""Paired remeasurement. A score gain alone cannot establish a junction."""
import sys
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from v9_validation import METHODS, register, dis_pair, farneback_pair
from profile7 import normal, sample
from track import interp
from evidence import NEAR, OTHER
from refine import accepted, combine, summarize, propose, check


def measure(a, get, p, arm, segment="end"):
    old = p[134].astype(float)
    line, changes = propose(a[52],old,segment=segment)
    idx = np.flatnonzero(np.isin(old[:,1],[r[0] for r in changes]))
    groups = [np.flatnonzero(old[idx,1]==y) for y,*_ in changes]
    trial = np.stack([old,line,2*old-line])[:,idx]
    seam = np.vstack((old[-8:],arm[:8]))
    q = np.vstack((trial.reshape(-1,2),seam)).astype('f')
    n = normal(seam)
    rows, ends = {}, {}
    for t in NEAR+OTHER:
        fields = dict(DIS=dis_pair(a[52],a[t]), Farneback=farneback_pair(a[52],a[t]))
        reg = register(a,t,q,arm[0],get,fields)
        images = [gaussian_filter(a[t].astype('f'),s) for s in (.4,.7,1.1)]
        if all(ok[-9:-7].all() for z,ok in reg.values()):
            ends[t] = {m:bool((sample(images[1],z[-16:],n,4)[7:9]>0).all())
                       for m,(z,ok) in reg.items()}
        if not all(ok[:-16].all() for z,ok in reg.values()):
            continue
        rows[t] = {}
        for m,(z,ok) in reg.items():
            pts = z[:-16].reshape(trial.shape)
            scans = []
            for image in images:
                pix = combine(interp(image,pts),groups)
                for w in (3,4,5):
                    score = combine(sample(image,pts,np.array([1.,0.]),w),groups)
                    scans.append(np.stack([pix,score],axis=1))
            rows[t][m] = np.stack(scans,axis=1).tolist()
    windows = {}
    for key,ts in [('near',NEAR),('earlier',OTHER)]:
        valid = [t for t in ts if t in rows]
        pair = [t for t in ts if t in ends]
        measurements = {m:summarize([rows[t][m] for t in valid]) for m in METHODS}
        windows[key] = dict(frames=valid, metrics=measurements, seam_frames=pair,
                            both_positive={m:sum(ends[t][m] for t in pair) for m in METHODS})
    active = accepted([w['metrics'] for w in windows.values()])
    check(np.array_equal(line[-1],old[-1]),'Endpoint moved')
    return dict(changes=changes, windows=windows, apply_subpixel=active,
                attach=False, candidate=line.tolist(), raw=rows, paired=ends)


def run():
    import json
    from prepare import dataset,compute
    from v51.dsa_v5_guard import load,OLD_ENDS
    from forest import audit
    from checks7 import verify_samples
    from project_config import require_field
    folder = ROOT/'outputs_v8'/'observed'
    before = load(ROOT/'outputs_v7'/'observed',7)
    current = load(folder,8)
    raw = json.loads((folder/'subpixel_v8.json').read_text())
    curve = np.asarray(raw['54'])
    check(set(map(int,raw))==set(current[1]),'Unexpected branch IDs')
    check(all(np.array_equal(raw[str(k)],v) for k,v in current[1].items() if k!=54),'Unexpected float edits')
    quality = audit(before,current,curve)
    quality.update(verify_samples(require_field('tracks'),*current,OLD_ENDS))
    a = dataset()[0]
    get = compute(a)
    report = measure(a,get,current[1],curve)
    report['upper'] = measure(a,get,current[1],curve,'upper')
    from panels import panels
    report['panels'] = panels(a,get,current[1][134],report['windows'])
    report['quality'] = quality
    return a,raw,report


if __name__=='__main__':
    import json
    _,_,r=run()
    print(json.dumps(r['windows']))
    print('Subpixel gate',r['apply_subpixel'])

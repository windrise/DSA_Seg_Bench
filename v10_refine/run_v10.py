"""Publish a new isolated review after geometry, retention and serialization checks."""
from pathlib import Path
import json
import time
import shutil
import tempfile
import numpy as np
from refine import check, accepted, interval_evidence


def encode(obj):
    return json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(',',':'))


def localize(raw, report):
    before = np.array(raw['134'],float)
    trial = before.copy()
    chosen = before.copy()
    edited = set()
    for part in [report['upper'],report]:
        check(not part['attach'],'Connection not permitted')
        allow = accepted([w['metrics'] for w in part['windows'].values()])
        check(allow==part['apply_subpixel'],'Unverified proposal')
        segment = np.asarray(part['candidate'])
        check(segment.shape==before.shape and np.array_equal(segment[:,1],before[:,1]),
              'Changes must be lateral only')
        check(np.array_equal(segment[[0,-1]],before[[0,-1]]),'Endpoint changed')
        check(np.max(np.abs(segment-before))<=.450001 and np.array_equal(np.rint(segment),before),
              'Out-of-bounds shift')
        for y,old,_,shift in part['changes']:
            check(y not in edited,'Overlapping proposals')
            edited.add(y)
            sel = before[:,1]==y
            check(sel.any() and np.isclose(old,before[sel,0].mean()),'Unexpected scanline')
            check(np.allclose(segment[sel,0]-before[sel,0],shift,atol=1e-6),'Shift mismatch')
            trial[sel]=segment[sel]
            if allow:
                chosen[sel]=segment[sel]
    if np.array_equal(chosen,before):
        return raw.copy(),trial.tolist()
    return {**raw, '134':chosen.tolist()},trial.tolist()


def render(raw,report):
    chosen,trial=localize(raw,report)
    def slim(part):
        return dict(evidence=interval_evidence(part), changes=part['changes'], windows=part['windows'],
                    apply_subpixel=part['apply_subpixel'])
    quality=report['quality']
    tracks=quality['tracks'].values()
    data=dict(images=report['panels'],
              paths={str(k):raw[str(k)] for k in (15,27,54,134,133,141)},
              chosen=chosen['134'], trial=trial, upper=slim(report['upper']), end=slim(report),
              grafts=quality['grafts'], pixels=quality['pixels'],
              hits=[sum(t[k] for t in tracks) for k in ('points','whole','own')])
    # Canonicalize whole-valued floats for reproducible offline previews.
    def canon(x):
        if isinstance(x,list):return [canon(v) for v in x]
        if isinstance(x,dict):return {k:canon(v) for k,v in x.items()}
        if isinstance(x,float) and x.is_integer():return int(x)
        return x
    html=Path(__file__).with_name('review.html.in').read_text(encoding='utf-8')
    check(html.count('__DATA10__')==1,'Invalid viewer template')
    return html.replace('__DATA10__',encode(canon(data)))


def main():
    from measure import run,ROOT
    from v51.dsa_v5_guard import load
    a,raw,report=run()
    chosen,trial=localize(raw,report)
    base=ROOT/'outputs_v8'/'observed'
    work=Path(tempfile.mkdtemp(prefix='.tmp-v10-',dir=ROOT))
    obs=work/'observed'
    obs.mkdir()
    for name in ('edges_table.csv','nodes_table.csv','centerline_tree_mask_1px.png',
                 'edge_polylines_v8.json'):
        shutil.copyfile(base/name,obs/name.replace('_v8','_v10'))
    if chosen == raw:
        shutil.copyfile(base/'subpixel_v8.json',obs/'subpixel_v10.json')
    else:
        (obs/'subpixel_v10.json').write_text(encode(chosen))
    actual=json.loads((obs/'subpixel_v10.json').read_text())
    tab,paths,mask=load(obs,10)
    old,poly,m=load(base,8)
    check(tab==old and np.array_equal(mask,m) and set(paths)==set(poly),'Graph changed')
    for k,q in paths.items():
        check(np.array_equal(q,poly[k]) and np.array_equal(np.rint(actual[str(k)]),q),
              'Digital mismatch B'+str(k))
        if k!=134:check(actual[str(k)]==raw[str(k)],'Changed unrelated subpixel geometry')
    check(actual==chosen,'Subpixel file mismatch')
    quality = report['quality']
    quality['unchanged_paths_vs_v7'] = quality.pop('unchanged_paths')
    quality['unchanged_paths_vs_v8_v9'] = len(paths)
    quality['unchanged_float_paths_vs_v8_v9'] = sum(actual[k]==raw[k] for k in raw)
    evidence = {'upper':interval_evidence(report['upper']), 'end':interval_evidence(report),
                'id':134, 'upstream_of_54':False, 'decision':'KEEP_OPEN'}
    (work/'segment_evidence_v10.json').write_text(encode(evidence))
    (work/'localization.json').write_text(encode(report))
    (work/'candidate_only_134.json').write_text(encode(trial))
    (work/'DSA_V10_末段复核.html').write_text(render(raw,report),encoding='utf-8')
    target=ROOT/'outputs_v10'
    if target.exists():target=ROOT/('outputs_v10_'+str(time.time_ns()))
    check(not target.exists(),'Target exists')
    work.rename(target)
    print('Published',target,'segments',report['upper']['apply_subpixel'],report['apply_subpixel'])


if __name__=='__main__':
    main()

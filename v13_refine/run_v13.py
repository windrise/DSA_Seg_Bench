"""Case-specific read-only B54/B27 evidence and synchronized full-frame viewer."""
import base64
import io
import json
from pathlib import Path
import sys
import tempfile
import time

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'v12_refine'))
from run_v12 import baseline, validate, encode, need, evaluate, render, viewer_data
from crossing import cross_section
from relative import relative
from exit_fan import exit_fan, refit

PAGE = 'DSA_V13_全幅对照.html'


def measure(a,get,p,prev,curves):
    near,early = curves['search']['frames']
    ids = near+early
    need(len(near)==len(early)==4 and len(set(ids+[52]))==9,
         'Expected eight different held-out frames')
    rows = {int(t):v for t,v in prev['rows'].items()}
    need(not curves['edit'] and not curves['attach'] and
         all(not rows[t]['rejected'] for t in ids), 'Unexpected input')
    core = cross_section(a,get,p,rows,ids)
    motion = relative(a,p,ids)
    valid = [t for t in ids if 'reject' not in motion[t]]
    threshold = .01
    compatibility = dict(frames=valid,threshold=threshold,
                         common=sum(motion[t]['loss']<=threshold for t in valid),
                         **{k:sum(x>threshold for t in valid for x in motion[t]['axes'][k])
                            for k in ('normal','tangent')})
    return dict(core=core, motion=motion, compatibility=compatibility,
                fan=exit_fan(a,get,p,near,early), local=refit(a,p,motion,near,early),
                decision=dict(state='KEEP_OPEN',attach=False,edit=False))


def viewer_data13(a,files,curves,report):
    data = viewer_data(a[52],files,curves)
    core = report['core']
    patches = {}
    for t in [52]+core['frames']:
        row = core['rows'][t]
        if not row['eligible']:
            continue
        x,y = np.rint(row['origin']).astype(int)
        crop = a[t,y-20:y+20,x-38:x+22]
        need(crop.shape==(40,60),'Cropped outside frame')
        stream = io.BytesIO()
        Image.fromarray(crop).save(stream,'PNG')
        patches[t] = dict(image='data:image/png;base64,'+
                          base64.b64encode(stream.getvalue()).decode(),
                          box=[x-38.5,y-20.5,60,40])
    local = report['local'].copy()
    if not local['unavailable']:
        local['tests'] = {k:{name:v for name,v in result.items() if name!='rows'}
                          for k,result in local['tests'].items()}
    data.update(patches=patches, core=core, quality=report['quality'],
                compatibility=report['compatibility'],
                fan={k:report['fan'][k] for k in ('tested','eligible','detected')},
                local=local)
    return data


def preview(a,files,curves,report):
    data = viewer_data13(a,files,curves,report)
    template = Path(__file__).with_name('viewer.html.in').read_text(encoding='utf8')
    return render(template,data)


def publish(root,a,files,curves,report):
    need(report['decision']==dict(state='KEEP_OPEN',attach=False,edit=False),
         'Read-only evidence only')
    with tempfile.TemporaryDirectory(dir=root,prefix='.tmp-v13-') as folder:
        stage = Path(folder)/'review'
        stage.mkdir()
        (stage/'crossing_evidence.json').write_text(encode(report),encoding='utf8')
        (stage/PAGE).write_text(preview(a,files,curves,report),encoding='utf8')
        need(baseline(root)==files,'Observed geometry changed')
        target = root/'outputs_v13'
        if target.exists():
            target = root/('outputs_v13_'+str(time.time_ns()))
        need(not target.exists(),'Existing destination')
        stage.rename(target)
    return target


def main():
    from prepare import dataset,compute
    from verify import assess
    files = baseline(ROOT)
    p,quality = validate(ROOT,files)
    a = dataset()[0]
    get = compute(a)
    prior = json.loads((ROOT/'outputs_v10'/'localization.json').read_text())
    prev = assess(a,get,p,prior['windows'])
    curves = evaluate(a,get,p,prev)
    report = measure(a,get,p,prev,curves)
    report['quality'] = quality
    print('Core',report['core']['frames'],report['core']['positive'],report['core']['recovery'])
    print('Compatible',report['compatibility'])
    print('Fan',report['fan']['eligible'],report['fan']['detected'])
    for bias,trial in report['local'].get('tests',{}).items():
        print('Refit, drift / evaluated / raw / full / half',bias,
              *(len(trial[k]) for k in ('valid','raw','full','half')))
    target = publish(ROOT,a,files,curves,report)
    print('Published',target)
    print('Retained',quality['edges'],quality['grafts'],quality['pixels'], 'lost',quality['lost'])


if __name__=='__main__':
    main()

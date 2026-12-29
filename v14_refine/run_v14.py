"""V14. Characterize sliding, rotation and bending without editing topology."""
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
sys.path.insert(0,str(ROOT/'v13_refine'))
from run_v13 import (baseline, validate, need, evaluate, measure, render, encode,
                     viewer_data13, relative)
from arm import arm_check
from dual import dual_check
from landmark import LEVEL, landmark, compare

PAGE = 'DSA_V14_全幅对照.html'


def flags(row,model,pixels):
    """Conservative evidence checks. A passing frame still requires review."""
    reasons = []
    if row['within54']>LEVEL or row['within27']>LEVEL:
        reasons.append('within_branch')
    if any(z['boundary'] or z['ncc']<.9 for z in model['radii'].values()):
        reasons.append('weak_wall')
    family = model['profiles'][6]
    if family['boundary'] or not family['allowed']:
        reasons.append('fit')
    if 0 in family['allowed']:
        reasons.append('zero_allowed')
    anchors = [z['slide'] for z in pixels.values() if z['valid']]
    if len(anchors)!=4:
        reasons.append('missing_anchor')
    else:
        if min(anchors)<=0<=max(anchors):
            reasons.append('anchor_sign')
        if min(map(abs,anchors))<=1:
            reasons.append('small')
        if any(x*y<=0 for x in anchors for y in family['allowed']):
            reasons.append('direction')
    return reasons


def audit(a,p,prior):
    primary = prior['motion']
    need(52 not in primary and len(primary)==8,'Unexpected reference or screening set')
    extra = [t for t in range(len(a)) if t!=52 and t not in primary]
    other = relative(a,p,extra)
    walls = landmark(a,p,{**primary,**other})
    need(set(other)==set(extra),'Incomplete transfer screen')
    groups = {}
    for name,motion in (('fixed',primary),('extra',other)):
        ids = [t for t,row in motion.items() if 'reject' not in row]
        arm = arm_check(a,p,motion)
        dual = dual_check(a,p,motion,arm)
        rejected = {t:flags(motion[t],walls[t],dual['rows'][t]['pixels']) for t in ids}
        groups[name] = dict(screened=len(motion),frames=ids,compare=compare(walls,ids),
                            arms=arm,dual=dual,flags=rejected,
                            review=[t for t,why in rejected.items() if not why])
    return dict(groups=groups,walls=walls,motion={**primary,**other},
                decision=dict(state='KEEP_OPEN',edit=False,attach=False))


def crop(im,xy):
    x,y = np.rint(xy).astype(int)
    patch = im[y-25:y+31,x-40:x+56]
    need(patch.shape==(56,96) and patch.dtype==np.uint8,'Invalid motion crop')
    buf = io.BytesIO()
    Image.fromarray(patch).save(buf,'PNG')
    return 'data:image/png;base64,'+base64.b64encode(buf.getvalue()).decode()


def panel_data(a,report,origin):
    payload = dict(groups={},frames={},reference=crop(a[52],origin))
    for name,g in report['groups'].items():
        dual = g['dual']
        payload['groups'][name] = dict(screened=g['screened'],ids=g['frames'],
            compare=g['compare'],tests=dual['tests'],complete=dual['pixel_complete'],
            flips=dual['pixel_flips'],review=g['review'])
        for t in g['frames']:
            row = report['motion'][t]
            pixels = dual['rows'][t]['pixels']
            estimates = {k:v['slide'] if v['valid'] else None for k,v in pixels.items()}
            profiles = report['walls'][t]['profiles']
            payload['frames'][t] = dict(image=crop(a[t],origin+row['init']),
                zero=[0 in profiles[limit]['allowed'] for limit in (0,3,6)],
                fits=[bool(profiles[limit]['allowed']) for limit in (0,3,6)],
                anchors=estimates,flags=g['flags'][t])
    return payload


def preview(a,files,curves,prior,report):
    data = viewer_data13(a,files,curves,prior)
    data['motion14'] = panel_data(a,report,np.array(data['paths']['54'][0]))
    template = (ROOT/'v13_refine'/'viewer.html.in').read_text(encoding='utf8')
    extra = Path(__file__).with_name('motion.html.in').read_text(encoding='utf8')
    need(extra.count('<!--SCRIPT-->')==1 and template.count('</script>')==1 and
         '<section>' in template and template.count('V13')==2,'Viewer format changed')
    panel,script = extra.split('<!--SCRIPT-->')
    template = template.replace('V13','V14').replace('<section>',panel+'<section>',1)
    return render(template.replace('</script>',script+'</script>'),data)


def publish(root,a,files,curves,prior,report):
    need(all(r['decision']==dict(state='KEEP_OPEN',edit=False,attach=False)
             for r in (prior,report)),'No topology changes')
    with tempfile.TemporaryDirectory(dir=root,prefix='.tmp-v14-') as tmp:
        stage = Path(tmp)/'review'
        stage.mkdir()
        (stage/'motion_evidence.json').write_text(encode(report),encoding='utf8')
        (stage/PAGE).write_text(preview(a,files,curves,prior,report),encoding='utf8')
        need(baseline(root)==files,'Observed geometry changed')
        target = root/'outputs_v14'
        if target.exists():
            target = root/('outputs_v14_'+str(time.time_ns()))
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
    initial = json.loads((ROOT/'outputs_v10'/'localization.json').read_text())
    prev = assess(a,get,p,initial['windows'])
    curves = evaluate(a,get,p,prev)
    prior = measure(a,get,p,prev,curves)
    prior['quality'] = quality
    print('V13 valid',prior['compatibility']['frames'])
    report = audit(a,p,prior)
    report['quality'] = quality
    for name,g in report['groups'].items():
        dual = g['dual']
        print(name,g['frames'],'complete',dual['pixel_complete'],'flip',dual['pixel_flips'],
              'review',g['review'])
        print('B27 width, tangent hits',
              [(round(info['span'],2) if info['span'] is not None else None,info['tangent'])
               for info in g['compare'].values()])
        print('Slide / rotation / bend / combined / local (hits, valid)',
              [(dual['tests'][k]['pixel_hits'],dual['tests'][k]['pixel_valid'])
               for k in ('shift','rotation','bend','opposing_bend','local_shift')])
    print('Published',publish(ROOT,a,files,curves,prior,report))
    print('Retained',quality['edges'],quality['grafts'],quality['pixels'],'lost',quality['lost'])


if __name__=='__main__':
    main()

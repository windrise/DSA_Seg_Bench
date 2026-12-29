"""Read-only probe run. Only a diagnostic JSON and a private viewer are published."""
import base64
from io import BytesIO
import json
from pathlib import Path
import tempfile
import time

import numpy as np
from PIL import Image
from verify import assess, ROOT, require

PAGE = 'DSA_V11_接缝与投影复核.html'
FILES = ('edges_table.csv','nodes_table.csv','centerline_tree_mask_1px.png',
         'edge_polylines_v10.json','subpixel_v10.json')


def encode(v):
    return json.dumps(v, allow_nan=False, ensure_ascii=False, separators=(',', ':'))


def baseline(root):
    """This case expects V10 to have rejected both candidate displacements."""
    folder = root/'outputs_v10'/'observed'
    data = {name:(folder/name).read_bytes() for name in FILES}
    for name, value in data.items():
        ref = root/'outputs_v8'/'observed'/name.replace('_v10', '_v8')
        require(ref.read_bytes() == value, 'V10 baseline differs from observed V8: '+name)
    return data


def validate(root, data):
    from v51.dsa_v5_guard import load, OLD_ENDS
    from checks7 import verify_samples
    from forest import audit
    from project_config import require_field
    prev = load(root/'outputs_v7'/'observed', 7)
    current = load(root/'outputs_v10'/'observed', 10)
    p = {int(k):np.asarray(q, float) for k,q in json.loads(data['subpixel_v10.json']).items()}
    require(set(p)==set(current[1]) and all(np.array_equal(np.rint(p[k]) if k==54 else p[k], q)
                for k,q in current[1].items()), 'Subpixel baseline mismatch')
    check = audit(prev, current, p[54])
    check.update(verify_samples(require_field('tracks'), *current, OLD_ENDS))
    check['unchanged_paths_vs_v7'] = check.pop('unchanged_paths')
    return p, check


def preview(a, report):
    rows = {}
    for t, row in report['rows'].items():
        x,y = np.rint(row['xy']['tip'][0]).astype(int).tolist()
        patch = a[t, y-15:y+13, x-18:x+16]
        require(patch.shape == (28,34) and patch.dtype == np.uint8, 'Invalid image crop')
        buf = BytesIO()
        Image.fromarray(patch).save(buf, 'PNG')
        rows[t] = dict(box=[x-18.5, y-15.5, 34, 28],
                       image='data:image/png;base64,'+base64.b64encode(buf.getvalue()).decode(),
                       xy=row['xy'], rejected=row['rejected'], arms=row['arms'], b27=row['b27'], envelope=row['envelope'],
                       **{m:v[4] for m,v in row['trials'].items()})
    data = {**report, 'rows':rows}
    template = Path(__file__).with_name('review.html.in').read_text(encoding='utf8')
    require(template.count('__REPORT__') == 1, 'Expected one data block')
    return template.replace('__REPORT__', encode(data).replace('<', r'\u003c'))


def publish(root, a, report, data):
    require(not report['decision']['attach'] and not report['sensitivity']['attach'],
            'Attempted topology edit')
    with tempfile.TemporaryDirectory(prefix='.tmp-v11-', dir=root) as folder:
        stage = Path(folder)/'review'
        stage.mkdir()
        (stage/'evidence.json').write_text(encode(report), encoding='utf8')
        (stage/PAGE).write_text(preview(a, report), encoding='utf8')
        require(baseline(root)==data, 'Observed files changed during verification')
        target = root/'outputs_v11'
        if target.exists():
            target = root/('outputs_v11_'+str(time.time_ns()))
        require(not target.exists(), 'Destination exists')
        stage.rename(target)
    return target


def main():
    from prepare import dataset, compute
    data = baseline(ROOT)
    p, check = validate(ROOT, data)
    prior = json.loads((ROOT/'outputs_v10'/'localization.json').read_text())
    a = dataset()[0]
    report = assess(a, compute(a), p, prior['windows'])
    report['quality'] = check
    target = publish(ROOT, a, report, data)
    print('Published', target, report['decision'])
    print('Preserved', check['edges'], 'edges,', check['grafts'], 'grafts,', check['pixels'], 'pixels')
    for name, v in report['windows'].items():
        group = v['screened']
        print(name, group['frames'], {k:m[4] for k,m in group['strict']['local'].items()})
        print('Motion', v['flow_valid'], v['motion'])


if __name__ == '__main__':
    main()

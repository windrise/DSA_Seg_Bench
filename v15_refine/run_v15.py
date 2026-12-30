"""Read-only early wash-in and equal-radius depth audit for the V14 viewer."""
import base64
import csv
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import time

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'v13_refine'))
from propagation import study, probe
from depth15 import depth_check, _probe, sections

PAGE = 'DSA_V15_全幅对照.html'
PREVIOUS = ROOT/'outputs_v14'/'DSA_V14_全幅对照.html'
KEEP = dict(state='KEEP_OPEN', edit=False, attach=False)


def encode(obj):
    return json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(',', ':'))


def display_path(path):
    """Use the V12–14 renderer's Python round, only for verifying the display."""
    return [[round(float(x), 5) for x in point] for point in path]


def verify_page(page, ref, p, quality, inventory):
    """Require identical source image, branch geometry, links and graft flags."""
    data = json.loads(page.split('const D=', 1)[1].split(', $=k', 1)[0])
    raw = base64.b64decode(data['image'].split(',', 1)[1], validate=True)
    if not np.array_equal(np.array(Image.open(io.BytesIO(raw))), ref):
        raise ValueError('Different reference frame')
    if (data['quality'] != json.loads(encode(quality)) or data['branches'] != inventory or
            set(inventory) != set(data['paths']) or set(map(int, inventory)) != set(p) or
            any(display_path(p[int(k)]) != v for k, v in data['paths'].items())):
        raise ValueError('Different forest or inventory')
    if (len(p) != 172 or 3 in p or any(inventory[k][0] for k in ('54', '70')) or
            sum(row[1] for row in inventory.values()) != 37 or
            [quality[k] for k in ('pixels', 'lost', 'added')] != [4826, 0, 0]):
        raise ValueError('Unexpected baseline')


def inventory_from_csv(binary):
    rows = csv.DictReader(io.StringIO(binary.decode('utf-8-sig')))
    return {r['branch_id']:[int(r['parent_branch_id']), r['is_residual_graft'].lower() == 'true']
            for r in rows if r['in_final_tree'].lower() in ('true', '1')}


def crop(im, xy):
    x, y = np.rint(xy).astype(int)
    patch = im[y-23:y+29, x-53:x+47]
    if patch.shape != (52, 100) or patch.dtype != np.uint8:
        raise ValueError('Invalid crop')
    buf = io.BytesIO()
    Image.fromarray(patch).save(buf, 'PNG')
    return dict(image='data:image/png;base64,'+base64.b64encode(buf.getvalue()).decode(),
                box=[x-53.5, y-23.5, 100, 52])


def evidence(a, p, quality):
    return dict(quality=quality, decision=KEEP.copy(), timing=study(a, p), depth=depth_check(a, p))


def viewer_payload(a, p, report):
    timing, depth = report['timing'], report['depth']
    paths = {}
    for name, track in timing['paths'].items():
        if track['slope'] is None or not all(r['valid'] for r in track['rows'].values()):
            continue
        scans = probe(p, track['slope'])
        frames = {}
        for t, row in track['rows'].items():
            loc = row['shift']
            lines = {k:(v[:, 1]+loc).round(2).tolist() for k, v in scans.items()}
            frames[t] = dict(**crop(a[t], p[54][0]+loc), lines=lines)
        paths[name] = dict(frames=frames, curves=track['curves'])
    q, _ = sections(p[27], 0, len(p[27]), 9)
    s = np.r_[0., np.cumsum(np.linalg.norm(np.diff(q[:, 9], axis=0), axis=1))]
    scans = {}
    for t, row in depth['frames'].items():
        if 'reject' in row:
            continue
        z = row['shift']
        root = p[54][0]+[0, row['offset']]
        pts = [_probe(q, s, root, delta=d, radii=range(-9, 4))[:, 1]+z for d in range(-2, 3)]
        scans[t] = dict(**crop(a[int(t)], root+z), probes=np.asarray(pts).round(2).tolist(),
                        bands=row['sweep']['corridor'])
    if not paths or any(depth[g]['sweep'] is None for g in ('early', 'late')):
        raise ValueError('Insufficient evidence for this case viewer')
    return dict(paths=paths, counts=timing['counts'], frames=timing['frames'], scans=scans,
                depth={k:depth[k] for k in ('early', 'late')})


def render(page, payload):
    panel = Path(__file__).with_name('timing.html.in').read_text(encoding='utf8')
    heading = '<section id="v14">'
    if (any(page.count(tag) != 1 for tag in (heading, '</script>', '<title>DSA V14', '　V14</span>'))
            or panel.count('<!--SCRIPT-->') != 1 or panel.count('__V15__') != 1):
        raise ValueError('Unexpected viewer template')
    markup, code = panel.split('<!--SCRIPT-->')
    code = code.replace('__V15__', encode(payload).replace('<', r'\u003c'))
    return (page.replace('<title>DSA V14', '<title>DSA V15').replace('　V14</span>', '　V15</span>')
            .replace(heading, markup+heading).replace('</script>', code+'</script>'))


def publish(root, report, html, unchanged):
    if report['decision'] != dict(state='KEEP_OPEN', edit=False, attach=False):
        raise ValueError('No topology edits')
    with tempfile.TemporaryDirectory(dir=root, prefix='.tmp-v15-') as folder:
        stage = Path(folder)/'review'
        stage.mkdir()
        (stage/'propagation_evidence.json').write_text(encode(report), encoding='utf8')
        (stage/PAGE).write_text(html, encoding='utf8')
        if not unchanged():
            raise ValueError('Baseline changed during audit')
        target = root/'outputs_v15'
        if target.exists():
            target = root/('outputs_v15_'+str(time.time_ns()))
        if target.exists():
            raise FileExistsError(target)
        stage.rename(target)
    return target


def summarize(report):
    print('Timing', report['timing']['counts']['base'])
    for group in ('early', 'late'):
        part = report['depth'][group]
        print(group, part['accepted'], np.round(part['median']['bands'], 4),
              'sweep', np.round(part['sweep']['response'], 4))
    print('Retained', [report['quality'][k] for k in ('edges', 'grafts', 'pixels', 'lost', 'added')])
    values = [report['timing']['counts'], report['quality']]
    for g in ('early', 'late'):
        values.append(np.round(report['depth'][g]['sweep']['corridor'], 4).tolist())
    print('Metrics digest', hashlib.sha256(encode(values).encode()).hexdigest())


def main():
    sys.path.insert(0, str(ROOT/'v14_refine'))
    from run_v14 import baseline, validate
    from prepare import dataset
    files = baseline(ROOT)
    p, quality = validate(ROOT, files)
    a = dataset()[0]
    page = PREVIOUS.read_text(encoding='utf8')
    inventory = inventory_from_csv(files['edges_table.csv'])
    verify_page(page, a[52], p, quality, inventory)
    report = evidence(a, p, quality)
    html = render(page, viewer_payload(a, p, report))
    verify_page(html, a[52], p, quality, inventory)
    target = publish(ROOT, report, html, lambda: baseline(ROOT) == files and
                     PREVIOUS.read_text(encoding='utf8') == page)
    summarize(report)
    print('Published', target)


if __name__ == '__main__':
    main()

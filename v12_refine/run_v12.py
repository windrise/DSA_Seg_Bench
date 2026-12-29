"""Generate a private full-frame viewer and separate candidate evidence."""
import base64
import csv
import io
import json
from pathlib import Path
import tempfile
import time
import numpy as np
from PIL import Image
from search import ROOT, search, projected_wall, timing, need
from run_v11 import baseline, validate, encode

PAGE = 'DSA_V12_完整结果.html'


def evaluate(a, get, p, prev):
    rows = {int(k):v for k,v in prev['rows'].items()}
    near, early = (prev['windows'][k]['screened']['frames'] for k in ('near','earlier'))
    need(prev['decision']['state']=='KEEP_OPEN' and not prev['decision']['attach'],
         'Unexpected V11 decision')
    need(np.allclose(rows[52]['xy']['start'][0], p[54][0]) and
         np.allclose(rows[52]['xy']['tip'][0], p[134][-1]), 'Endpoint mismatch')
    curves = search(a,get,p[54],rows,near,early)
    wall = projected_wall(a,get,p,rows,near+early,np.array(curves['straight'][-1]['path'])[::2])
    signals = timing(a, rows, prev['normals'])
    return dict(search=curves, timing=signals, wall=wall, attach=False, edit=False)


def viewer_data(raw, files, report):
    need(raw.shape==(512,512) and raw.dtype==np.uint8, 'Expected full reference frame')
    stream = io.BytesIO()
    Image.fromarray(raw).save(stream,'PNG')
    paths = json.loads(files['subpixel_v10.json'])
    rows = csv.DictReader(io.StringIO(files['edges_table.csv'].decode('utf-8-sig')))
    branches = {r['branch_id']: [int(r['parent_branch_id']),r['is_residual_graft'].lower()=='true']
                for r in rows if r['in_final_tree'].lower() in ('true','1')}
    need(set(branches)==set(paths) and len(paths)==172 and
         sum(v[1] for v in branches.values())==37, 'Unexpected branch inventory')
    need('3' not in paths and all(branches[k][0]==0 for k in ('54','70')), 'Topology changed')
    wall = [v for v in report['wall'].values() if v['valid'][9]]
    selected = report['search']['selected']
    data = dict(image='data:image/png;base64,'+base64.b64encode(stream.getvalue()).decode(),
                paths=paths, branches=branches, selected=selected,
                straightPass=[v['settings'] for v in report['search']['straight']], n=report['search']['n'],
                coverage=report['search']['coverage'],
                widths=report['timing']['widths'], times=report['timing']['frames'],
                clearance=[v['clearance'][9] for v in wall],
                null=[v['nominal'][0][2] for v in report['search']['null']])
    return data


def render(template, data):
    def canon(v):
        if isinstance(v,dict):
            return {k:canon(x) for k,x in v.items()}
        if isinstance(v,list):
            return [canon(x) for x in v]
        if isinstance(v,float):
            x = round(v,5)
            return int(x) if x.is_integer() else x
        return v
    need(template.count('__DATA__')==1, 'Viewer template mismatch')
    return template.replace('__DATA__',encode(canon(data)).replace('<',r'\u003c'))


def preview(raw, files, report):
    template = Path(__file__).with_name('viewer.html.in').read_text(encoding='utf8')
    return render(template, viewer_data(raw, files, report))


def publish(root, a, files, report):
    need(report['edit'] is False and report['attach'] is False, 'No graph writes allowed')
    with tempfile.TemporaryDirectory(dir=root,prefix='.tmp-v12-') as folder:
        stage = Path(folder)/'review'
        stage.mkdir()
        (stage/'candidate_evidence.json').write_text(encode(report),encoding='utf8')
        (stage/PAGE).write_text(preview(a[52],files,report),encoding='utf8')
        need(baseline(root)==files, 'Observed files changed during analysis')
        target = root/'outputs_v12'
        if target.exists():
            target = root/('outputs_v12_'+str(time.time_ns()))
        need(not target.exists(), 'Existing destination')
        stage.rename(target)
    return target


def main():
    from prepare import dataset, compute
    from verify import assess
    files = baseline(ROOT)
    p, quality = validate(ROOT,files)
    a = dataset()[0]
    get = compute(a)
    prior = json.loads((ROOT/'outputs_v10'/'localization.json').read_text())
    prev = assess(a,get,p,prior['windows'])
    report = evaluate(a,get,p,prev)
    report['quality'] = quality
    target = publish(ROOT,a,files,report)
    print('Published',target)
    print('Coverage',report['search']['coverage'])
    print('Selected',[(v['settings'],v['robust']) for v in report['search']['selected']])
    print('Timing',report['timing']['frames'],report['timing']['widths'][1]['same'])
    print('Retained',quality['edges'],quality['grafts'],quality['pixels'])


if __name__=='__main__':
    main()

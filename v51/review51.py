"""V5.1 conservative geometry cleanup and release checks."""
from pathlib import Path
import json
from collections import Counter
import numpy as np
from scipy.spatial import cKDTree
from v51 import dsa_v5_guard as guard

def factor_support(graph, old, out):
    # Only junction stubs created during splitting. Never prune a measured leaf.
    active=[e for e in graph['edges_table'] if e['in_final_tree']]
    parents={int(e['parent_branch_id']) for e in active}
    oldparents={int(e['parent_branch_id']) for e in old if e['in_final_tree']}
    legacy_tips={(int(e['to_y']),int(e['to_x'])) for e in old
                 if e['in_final_tree'] and int(e['branch_id']) not in oldparents}
    supports=[]
    for e in active:
        b=int(e['branch_id'])
        a=graph['polys'][b]
        if b in parents or not e.get('factor_note','').startswith('parent_tail_from_'):
            continue
        if len(a)>4 or str(e.get('v4_branch_id','')) not in set(map(str,oldparents)):
            continue
        if any(tuple(p) in legacy_tips for p in a):
            continue
        e.update(in_final_tree=False,merge_status='JUNCTION_SUPPORT',verdict='JUNCTION_SUPPORT',
                 existence_status='JUNCTION_SUPPORT',artifact_triage='JUNCTION_SUPPORT',
                 link_status='JUNCTION_SUPPORT',frame_stability=None)
        supports.append(dict(id=b,source=e['v4_branch_id'],xy=a[:,::-1].tolist()))
    ids={int(e[k]) for e in active if e['in_final_tree'] for k in ('from_node_id','to_node_id')}
    graph['nodes_table']=[n for n in graph['nodes_table'] if int(n['node_id']) in ids]
    (Path(out)/'junction_support.json').write_text(json.dumps(supports,indent=1))
    print('Archived junction-only stubs:',len(supports))
    return supports

def vote(a,b,holdout):
    keys=sorted(set(a)&set(b))
    def counts(ks):
        cur=sum(a[k]-b[k]>1e-6 for k in ks)
        alt=sum(b[k]-a[k]>1e-6 for k in ks)
        return [int(cur),int(alt),int(len(ks)-cur-alt)]
    return counts(keys),counts([k for k in keys if k in holdout])

def run_checks(old_dir,stage):
    stage=Path(stage)
    v4=guard.load(Path(old_dir),4)
    v=guard.load(stage,5)
    guard.geometry(*v4)
    guard.check(len(v4[0])==141 and v4[2].sum()==5003,'V4 baseline changed')
    summary=guard.verify(v4,v)
    guard.check(not any(summary['拓扑提醒'].values()),'new prefix overlap or backtracking')
    summary['negative_tests']=guard.self_test(v4,v)
    rows,p,m=v
    tree=cKDTree(np.argwhere(m)[:,::-1])
    old_tree=np.argwhere(v4[2])[:,::-1]
    dist=tree.query(old_tree)[0]
    summary['old_px_count']=int(len(dist))
    summary['old_px_gt2']=old_tree[dist>2].tolist()
    summary['old_px_same']=int(sum(dist==0))
    summary['shared_step_overflow']=sum(len(a)-1 for a in p.values())-len({
        tuple(sorted((tuple(u),tuple(t)))) for a in p.values() for u,t in zip(a,a[1:])})
    # Check every original graft with its mapped edge(s), compensating for protected
    # junction normalization; only audited duplicate containment permits retirement.
    merged=json.loads((stage/'backtrack_cleanup_log.json').read_text())['merge_log']
    dup={str(z['short_v4']):z for z in merged if z['short_bid']==int(z['short_v4'])} if all(str(z['short_v4']).isdigit() for z in merged) else {}
    details={}
    for bid,r in v4[0].items():
        if r['is_residual_graft'].lower()!='true':continue
        pts=v4[1][bid]
        mids=[j for j,row in rows.items() if row['v4_branch_id']==str(bid)]
        if not mids:
            z=dup.get(str(bid))
            guard.check(z is not None and z['contained_frac_2px']>=.90 and z['long_bid'] in p,
                        f'No mapping for graft B{bid}')
            mids=[z['long_bid']]
            d=cKDTree(p[mids[0]]).query(pts)[0]
            guard.check(float((d<=2).mean())>=.9 and float(d.max())<=3,'weak duplicate')
            details[bid]=dict(merged_into=mids,over2=int(sum(d>2)))
            continue
        arc=np.r_[0,np.cumsum(np.linalg.norm(np.diff(pts,axis=0),axis=1))]
        body=pts[arc>=5]
        if not len(body):body=pts[-1:]
        d=cKDTree(np.vstack([p[i] for i in mids])).query(body)[0]
        guard.check(float(d.max())<=2,f'V4 graft B{bid} centerline lost after junction')
        details[bid]=dict(mapped=mids,body=len(body),dmax=round(float(d.max()),3))
    summary['graft_check']=details
    summary['artifact_counts']=dict(Counter(r['artifact_triage'] for r in rows.values()))
    for r in rows.values():
        if int(r['alt_parent_branch_id'])<0 or int(r.get('comparison_frames') or 0)==0:
            guard.check(r['frame_stability']=='','unobserved vote reported')
    for fn in ('display','centering','existence','link'):
        val=np.load(stage/(fn+'_1px.npy'))
        guard.check(np.isfinite(val).all() and (val[~m]==0).all() and val.min()>=0 and val.max()<=1,fn)
    summary['support_n']=len(json.loads((stage/'junction_support.json').read_text()))
    (stage/'release_checks.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False))
    with (stage/'audit.txt').open('a') as out:
        print('\nV5.1 release checks',file=out)
        print('Archived junction support rows',summary['support_n'],'(not vessels or artifact removals)',file=out)
        print('Verified original residual rows',len(details),'Negative tests passed',len(summary['negative_tests']),file=out)
        print('Missing comparative evidence is N/A. See release_checks.json and junction_support.json.',file=out)
    print('V5.1 final verification:',len(rows),int(m.sum()),len(details),len(summary['negative_tests']))

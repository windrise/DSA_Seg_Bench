"""Measured forest and single-tree compatibility hypothesis have distinct semantics."""
import json,csv
from pathlib import Path
from scipy.ndimage import label
from PIL import Image
from profile7 import np,need

def dump(x):
    return json.dumps(x,ensure_ascii=False,allow_nan=False,separators=(',',':'))

def raster(paths):
    pts=np.vstack(list(paths.values()))
    m=np.zeros((512,512),bool)
    m[pts[:,1],pts[:,0]]=True
    return m

def rewrite(p,rows,d,compat=False):
    j=d['cut44'];i=d['cut70']
    new={k:q.copy() for k,q in p.items() if k not in (3,44)}
    new[54]=np.vstack((p[134][-1:],p[44][j:-1],p[54]))
    if not compat:new[70]=p[70][i:].copy()
    extra=1+max(int(r['to_node_id']) for r in rows.values())
    result={}
    for k,q in sorted(new.items()):
        r=rows[k]
        source=int(r['from_node_id']);dest=int(r['to_node_id']);parent=int(r['parent_branch_id'])
        status='UNCHANGED'
        if k==54:
            source=int(rows[134]['to_node_id']);parent=134;status='PROVISIONAL_REATTACHMENT'
        if k==70:
            if not compat:source=extra;parent=0;status='UNRESOLVED_INLET'
            else:status='UNVERIFIED_LEGACY_PREFIX'
        result[k]=dict(branch_id=k,parent_branch_id=parent,from_node_id=source,to_node_id=dest,
            from_x=int(q[0,0]),from_y=int(q[0,1]),to_x=int(q[-1,0]),to_y=int(q[-1,1]),
            length_px=round(float(np.linalg.norm(np.diff(q,axis=0),axis=1).sum()),3),n_centerline_px=len(q),
            in_final_tree=True,local_status=status,v4_branch_id=str(r['v4_branch_id']),is_residual_graft=r['is_residual_graft'],
            baseline_link_status=r['link_status'],baseline_artifact_triage=r['artifact_triage'],
            baseline_parent=int(r['parent_branch_id']),review_only_steps=i if compat and k==70 else 0)
    return result,new,raster(new)

def audit(p,rows,d,graph,compat=False):
    tab,g,m=graph
    need(set(tab)==set(g)==set(p)-{3,44},'unexpected branch removal')
    need(np.array_equal(raster(g),m),'raster mismatch')
    nodes={}; incoming={}; roots=set(); groups={}
    for k,q in g.items():
        r=tab[k]
        need(len(q)>1 and np.all(np.max(abs(np.diff(q,axis=0)),axis=1)==1),'not a unit path')
        need(not np.any((q[2:]==q[:-2]).all(1)),'reversal')
        for key,t in [('from',q[0]),('to',q[-1])]:
            idx=int(r[key+'_node_id'])
            need(nodes.setdefault(idx,tuple(t))==tuple(t)==(int(r[key+'_x']),int(r[key+'_y'])),'node inconsistency')
        src=int(r['from_node_id']);dst=int(r['to_node_id'])
        need(dst not in incoming,'two parents')
        incoming[dst]=k
        if not int(r['parent_branch_id']):roots.add(src)
        starts=groups.setdefault(src,set())
        need(tuple(q[1]) not in starts,'duplicated prefix');starts.add(tuple(q[1]))
        if k not in (54,70):
            need(np.array_equal(p[k],q) and int(r['parent_branch_id'])==int(rows[k]['parent_branch_id']),'protected path changed')
    for k,r in tab.items():
        par=int(r['parent_branch_id'])
        need(par==incoming.get(int(r['from_node_id']),0),'wrong branch parent')
        if par:need(not np.array_equal(g[par][-2],g[k][1]),'backtrack')
        seen=set();j=k
        while j:
            need(j not in seen,'cycle')
            seen.add(j);j=int(tab[j]['parent_branch_id'])
    cc=label(m,np.ones((3,3)))[1]
    need(cc==len(roots)==len(nodes)-len(tab)==(1 if compat else 2),'component count')
    need(int(tab[54]['parent_branch_id'])==134 and np.array_equal(g[54][-len(p[54]):],p[54]),'B54 changed body')
    need(np.array_equal(g[54],np.vstack((p[134][-1:],p[44][d['cut44']:-1],p[54]))),'unapproved bridge')
    need(np.array_equal(g[70],p[70] if compat else p[70][d['cut70']:]),'B70 tail lost')
    need(all(int(tab[k]['parent_branch_id'])==v for k,v in [(80,70),(85,80),(116,85),(62,54)]),'lost descendant')
    need(not (m&~raster(p)).any(),'new unsupported pixel')
    overlap=set(map(tuple,g[15]))&set(map(tuple,g[54]))
    need(len(overlap)==1 and overlap==(set(map(tuple,p[15]))&set(map(tuple,p[54]))) and not overlap.intersection(nodes.values()),'projected crossing became junction')
    grafts=[k for k,r in rows.items() if str(r['is_residual_graft']).lower()=='true']
    need(len(grafts)==37 and all(np.array_equal(g[k],p[k]) for k in grafts),'graft loss')
    return dict(edges=len(tab),nodes=len(nodes),components=cc,foreground=int(m.sum()),
                removed=int((raster(p)&~m).sum()),unchanged_grafts=len(grafts),added=0)

def save_graph(folder,graph):
    folder.mkdir()
    rows,g,m=graph
    (folder/'edge_polylines_v7.json').write_text(dump({k:q.tolist() for k,q in g.items()}))
    Image.fromarray(m.astype('uint8')*255).save(folder/'centerline_tree_mask_1px.png')
    nodes={};out={}
    for k,r in rows.items():
        s=r['from_node_id'];t=r['to_node_id']
        out[s]=out.get(s,0)+1
        nodes[s]=[s,r['from_x'],r['from_y']]
        nodes[t]=[t,r['to_x'],r['to_y']]
    with (folder/'nodes_table.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['node_id','x','y','children'])
        for k,n in sorted(nodes.items()):w.writerow(n+[out.get(k,0)])
    with (folder/'edges_table.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[54]))
        w.writeheader();w.writerows(rows.values())

"""Explicit topology takes precedence over 2-D mask connectivity."""
import numpy as np
from scipy.ndimage import label, binary_dilation
from graph7 import raster
from profile7 import need
from inlet import corridor


def revise(old, preview=False):
    rows,p,m = old
    need(set(p)==set(rows) and np.array_equal(m,raster(p)), "Invalid V7 input")
    need(int(rows[54]['parent_branch_id'])==134 and np.array_equal(p[134][-1],p[54][0]), "V7 seam changed")
    need(int(rows[70]['parent_branch_id'])==0, "Expected open B70")
    tab = {k:r.copy() for k,r in rows.items()}
    g = {k:q.copy() for k,q in p.items()}
    for r in tab.values():
        for key in ('branch_id','parent_branch_id','from_node_id','to_node_id'):
            r[key]=int(r[key])
    g[54] = g[54][1:]
    extra = 1+max(max(r['from_node_id'],r['to_node_id']) for r in tab.values())
    tab[54].update(parent_branch_id=0,from_node_id=extra,local_status='OPEN_SEAM_SUBPIXEL_ARM')
    if preview:
        g[70]=np.vstack((corridor(p)[3:5][::-1].astype(int),p[70]))
        tab[70].update(local_status='CANDIDATE_PREFIX_ONLY', review_only_steps=2)
    for k in (54,70):
        q=g[k]
        tab[k].update(from_x=int(q[0,0]),from_y=int(q[0,1]),n_centerline_px=len(q),
                      length_px=round(float(np.linalg.norm(np.diff(q,axis=0),axis=1).sum()),3))
    return tab,g,raster(g)


def audit(old, new, fine, preview=False):
    rows,p,before=old
    tab,g,m=new
    need(set(rows)==set(p)==set(tab)==set(g) and 3 not in g,'Branch inventory changed')
    need(np.array_equal(m,raster(g)) and not (before & ~m).any(),'Lost baseline pixels')
    need(np.array_equal(g[54],p[54][1:]) and np.array_equal(np.rint(fine),g[54]),'Unexpected B54 change')
    need(np.max(abs(fine-g[54]))<=.45 and np.array_equal(fine[8:],g[54][8:]),'Subpixel bounds')
    want=np.vstack((corridor(p)[3:5][::-1],p[70])) if preview else p[70]
    need(np.array_equal(g[70],want) and int(tab[70]['review_only_steps'])==(2 if preview else 0),'B70 changed')
    add=m & ~before
    need(int(add.sum())==(2 if preview else 0),'Incorrect candidate count')
    others=raster({k:v for k,v in g.items() if k!=70})
    need(not (add & binary_dilation(others,np.ones((3,3)))).any(),'New branch contact')
    nodes={};parents={};roots=set()
    for k,r in tab.items():
        q=g[k]
        need(len(q)>1 and np.all(np.max(abs(np.diff(q,axis=0)),axis=1)==1),'Invalid step')
        need(not np.any((q[2:]==q[:-2]).all(1)),'Backtracking')
        if k not in (54,70):
            need(np.array_equal(q,p[k]),'Changed B'+str(k))
        if k!=54:
            need(int(r['parent_branch_id'])==int(rows[k]['parent_branch_id']),'Changed parent')
        for role,t in [('from',q[0]),('to',q[-1])]:
            i=int(r[role+'_node_id'])
            need(nodes.setdefault(i,tuple(t))==tuple(t)==(int(r[role+'_x']),int(r[role+'_y'])),'Node mismatch')
        dst=int(r['to_node_id'])
        need(dst not in parents,'Two parents')
        parents[dst]=k
    for k,r in tab.items():
        src=int(r['from_node_id'])
        need(int(r['parent_branch_id'])==parents.get(src,0),'Parent mismatch')
        if src not in parents:roots.add(src)
        seen=set()
        while k:
            need(k not in seen,'Cycle')
            seen.add(k);k=int(tab[k]['parent_branch_id'])
    need(len(roots)==len(nodes)-len(tab)==3,'Unexpected forest')
    need(all(int(tab[k]['parent_branch_id'])==v for k,v in
             [(54,0),(70,0),(80,70),(85,80),(116,85),(62,54)]),'Topology changed')
    cross=set(map(tuple,g[15]))&set(map(tuple,g[54]))
    need(len(cross)==1 and not cross.intersection(nodes.values()),'False junction')
    grafts=[k for k,r in rows.items() if str(r['is_residual_graft']).lower()=='true']
    need(len(grafts)==37 and all(np.array_equal(g[k],p[k]) for k in grafts),'Thin branch regression')
    return dict(edges=len(tab), nodes=len(nodes), components=len(roots), raster_components=int(label(m,np.ones((3,3)))[1]),
                grafts=len(grafts), unchanged_paths=sum(np.array_equal(p[k],q) for k,q in g.items()),
                pixels=int(m.sum()), lost=int((before&~m).sum()), added=int(add.sum()))

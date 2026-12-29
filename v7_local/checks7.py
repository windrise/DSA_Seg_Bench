from graph7 import *
from profile7 import *
from scipy.spatial import cKDTree

def variations(a,get,p,d):
    j=d['cut44'];i=d['cut70']
    u=p[44];q=p[70]
    # Candidate endpoints fixed at the positions selected on the reference.
    tests=[('old44',u[1:j-4],4,slice(None)),('tail44',u[j:],4,slice(None)),
           ('B3',p[3][3:-2],8,slice(None)),('band',np.array(d['entrance']['center'])[3:-2],11,slice(None)),
           ('head70',q[2:i-2],4,slice(None)),('tail70',q[i:],4,slice(None)),
           ('seam',np.vstack([p[134][-8:],u[j:j+8]]),4,slice(6,10))]
    for l,z in enumerate(d['B53']):
        start,end=np.array(z['start']),np.array(z['end'])
        n=round(float(np.linalg.norm(start-end)))
        tests.append(('alt'+str(l),np.linspace(start,end,n+1),4,slice(n//2,-1)))
    out=[]
    for sigma in [.4,.7,1.1]:
        ims={t:gaussian_filter(a[t].astype('f'),sigma) for t in NEAR+OTHER+[52]}
        for dw in [-1,0,1]:
            test={}
            for name,path,w,r in tests:
                f=contrast(ims,get,path,w+dw,r)
                test[name]=[f['near']['median'],f['other']['median'],strong(f),weak(f)]
            out.append(dict(sigma=sigma,width_offset=dw,tests=test))
    return out

def verify_samples(ref,tab,g,m,oldends):
    summary={}
    tree=cKDTree(np.argwhere(m)[:,::-1])
    for key,b,expected in [('T019',92,87),('T153',94,54),('T169',98,44)]:
        x=np.asarray(ref[key])
        v=tree.query(x)[0];dist=cKDTree(g[b]).query(x)[0]
        need((v<=2).all() and (dist<=2).sum()==expected and (dist[8:-8]<=2).all(),key+' lost')
        summary[key]=dict(points=len(x),whole=int((v<=2).sum()),own=int((dist<=2).sum()))
    off=[[x,y] for x,y in oldends if not m[y,x]]
    need(len(off)==1 and list(oldends[0])==off[0],'Unexpected old landmark exclusion')
    return dict(tracks=summary,excluded_old_tip=off,other_old_tips=len(oldends)-len(off))

def negatives(p,rows,d,g):
    from copy import deepcopy
    tests=[]
    for name,k in [('missing92',92),('missing94',94),('missing98',98),('missing116',116),
                   ('reroute54',54),('bridge70',70),('shorten134',134),('relabel',3)]:
        tab,q,m=deepcopy(g)
        if name.startswith('missing'):del tab[k];del q[k]
        elif k==54:tab[k]['parent_branch_id']=15
        elif k==70:q[k]=p[k]
        elif k==134:q[k]=q[k][:-1]
        else:q[k]=p[k]
        try:audit(p,rows,d,(tab,q,raster(q)))
        except ValueError:tests.append(name)
        else:raise ValueError('Negative test not rejected '+name)
    return tests

def build(stage,a,rows,p,m,get,guard,ref,v4):
    d=profile(a,get,p,rows)
    changes=variations(a,get,p,d)
    report=dict()
    for flag,name in [(False,'observed'),(True,'connected_hypothesis')]:
        graph=rewrite(p,rows,d,flag)
        audit(p,rows,d,graph,flag)
        folder=stage/name
        save_graph(folder,graph)
        actual=guard.load(folder,7)
        report[name]=audit(p,rows,d,actual,flag)
        report[name].update(verify_samples(ref,*actual,guard.OLD_ENDS))
        report[name]['ordered_paths']=guard.targets(v4,actual)
        if flag:
            report[name]['topology']=guard.geometry(*actual)
            need(not any(report[name]['topology'].values()),'backtracking')
        else:
            report['negative_tests']=negatives(p,rows,d,graph)
            observed=graph
    saved={k:dict(old_path=p[k].tolist(),metadata=rows[k]) for k in [3,44,54,70]}
    (stage/'reversible_edits.json').write_text(dump(saved))
    orig=observed[1].copy()
    for k,entry in json.loads((stage/'reversible_edits.json').read_text()).items():
        orig[int(k)]=np.array(entry['old_path'])
    need(set(orig)==set(p) and all(np.array_equal(orig[k],p[k]) for k in p),'reversal')
    need(np.array_equal(raster(orig),m),'reversible mask')
    report['roll_back_exact']=True
    report['stable']={key:sum(int(v['tests'][key][h]) for v in changes) for key,h in
        [('old44',3),('tail44',2),('B3',3),('band',2),('head70',3),('tail70',2),('seam',2)]}
    report['bridges_supported']=sum(int(t[2]) for v in changes for k,t in v['tests'].items() if k.startswith('alt'))
    for fn,obj in [('audit',report),('evidence',d),('sensitivity',changes)]:
        (stage/(fn+'.json')).write_text(dump(obj))
    print(dump(report))
    return observed,d,report

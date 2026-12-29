"""Separate local temporal link evidence from the branch's own visibility.
Compare only distinct incoming arms on exactly the same observations.
"""
from evidence import *

def local_arms(b,cur,alt,rows,x,ix,r):
    def collect(k):
        # Alternative may join the middle of an edge. Ignore everything downstream.
        j=int(np.argmin(np.linalg.norm(x[ix[k]]-x[ix[b][0]],axis=1)))
        ids=ix[k][:j+1][::-1].tolist()
        seen={b}
        while len(ids)<37:
            seen.add(k)
            k=int(rows[k]['parent_branch_id'])
            if not k or k in seen:break
            ids+=ix[k][-2::-1].tolist()
        return np.array(ids[:37],int)
    left,right=collect(cur),collect(alt)
    child=ix[b][:37]
    arms=[child,left,right]
    disjoint=[]
    for j,ids in enumerate(arms):
        # Exclude the bifurcation, shared prefixes, and projection overlaps.
        z=ids[5:]
        other=np.concatenate([v for i,v in enumerate(arms) if i!=j])
        near,idx=cKDTree(x[other]).query(x[z])
        good=near>np.maximum(3.,r[z]+r[other[idx]])
        disjoint.append(z[good])
    return disjoint

def onset_bounds(series,keys):
    # Require observable weak->strong transition, never infer arrival from missing samples.
    h=[series[t][0] for t in keys if t>=32 and series[t][-1]]
    if len(h)<3:return
    cut=max(1.5,.35*np.median(h))
    hits=[t for t in keys if series[t][-1] and series[t][0]>=cut]
    for t in hits:
        if not any(t<j<=t+2 for j in hits):continue
        before=[j for j in keys if t-5<=j<t and series[j][0]<cut]
        if len(before)<2:return
        return (max(before),t)

def compare(b,rows,x,ix,r,scores,measure_trace=trace):
    row=rows[b]
    cur=int(row['parent_branch_id']);alt=int(row['alt_parent_branch_id'])
    rec={}
    def end(label,text):
        return dict(rec,link=label,why=text)
    if not cur or alt not in rows or cur==alt:
        return end('无可比候选','没有可独立比较的两条父支。')
    k=alt
    while k:
        if k==b:return end('排除回环','候选位于子树内部，接入会形成环。')
        k=int(rows[k]['parent_branch_id'])
    arms=local_arms(b,cur,alt,rows,x,ix,r)
    labels=np.empty(len(x),int)
    for k,v in ix.items():labels[v]=k
    rec['used']=[list(dict.fromkeys(labels[u].tolist())) for u in arms]
    counts=list(map(len,arms))
    rec['distinct']=counts
    if min(counts)<7:
        return end('独立路径过短','去掉分叉及共享部分，子支、原父路径和候选路径各剩 %d、%d、%d 个采样点，至少各需 7 点。'%tuple(counts))
    zz=[measure_trace(scores,u) for u in arms]
    tt=sorted(set(zz[0])&set(zz[1])&set(zz[2]))
    rec['common']=tt
    bounds=[onset_bounds(z,tt) for z in zz]
    rec['bounds']=bounds
    if all(bounds):
        (lo,hi),cp,ap=bounds
        rec['delays']=[[lo-v[1],hi-v[0]] for v in (cp,ap)]
    wins=[]
    for win in (OTHER,NEAR):
        obs=[t for t in tt if t in win and zz[0][t][-1]]
        wins.append([sum(zz[k][t][-1] for t in obs) for k in (1,2)]+[len(obs)])
    rec['paired']=wins
    w,n=wins
    txt='子支可见时，原父路径与候选路径在 32–42 帧分别通过 %d/%d、%d/%d，在邻帧通过 %d/%d、%d/%d。'%(w[0],w[2],w[1],w[2],n[0],n[2],n[1],n[2])
    if min(w[2],n[2])<3:
        return end('共同观测不足',f'三条局部路径共有 {len(tt)} 帧可比。两个时窗中子支有效显影各 {w[2]}、{n[2]} 帧，至少各需 3 帧。')
    txt+=' 比较的上游片段为 '+ ' 与 '.join('、'.join('B'+str(i) for i in ks) for ks in rec['used'][1:])+'。'
    if 'delays' in rec:
        txt+=' 原父和候选的子支延迟区间分别为 %s、%s 帧。'%tuple(rec['delays'])
    else:txt+=' 共同观测不足以测出三条路径的显影先后。'
    for j,label in enumerate(('原父路径响应更稳定','候选路径响应更稳定')):
        if all(h[j]*4>=3*h[2] and h[1-j]*3<=h[2] for h in wins):
            return end(label,txt)
    return end('时序未分辨',txt)

def result(rows,p,obs,measure_trace=trace):
    scores,replay,x,ix,r,checks=obs
    records=[]; traces={}
    for b,row in sorted(rows.items()):
        def assess(indices):
            z=measure_trace(scores,indices)
            rv=[measure_trace(k,indices) for k in replay]
            return describe(z,rv),dict(measured=z,controls=rv)
        ii=part(ix[b])
        desc,traces[b]=assess(ii)
        local=[]
        for seg in np.array_split(ii,max(1,len(ii)//20)):
            d,_=assess(seg);d.pop('series')
            local.append(d)
        records.append(dict(id=b,p=int(row['parent_branch_id']),alt=int(row['alt_parent_branch_id']),
                 xy=p[b].tolist(),flag=row['artifact_triage'].startswith('SUSPECT'),
                 uncertain=row['link_status']=='UNCERTAIN_LINK',windows=local,**desc,**compare(b,rows,x,ix,r,scores,measure_trace)))
    return records,traces

"""Sensitivity tests: use the same evidence with stricter/weaker bilateral support gates.
Compare contrast intensity and event frequencies; hold the time windows fixed.
"""
from links import *
def select(rows,p,obs):
    data,details=result(rows,p,obs)
    # Vary the required proportion of points with BOTH flanks brighter.
    def threshold(level):
        def modified(values,idx,minimum=7):
            z=trace(values,idx,minimum)
            return {i:(c,g,f,n,c>0 and g>0 and f>level) for i,(c,g,f,n,_) in z.items()}
        return modified
    for level in (.55,.65):
        new,_=result(rows,p,obs,threshold(level))
        for d,trial in zip(data,new):
            d.setdefault('sensitivity',[]).append([trial['state'],trial['link'],trial['votes'],trial['other'][0]])
    for d in data:
        stable=all(t[0]==d['state'] for t in d['sensitivity'])
        linkstable=all(t[1]==d['link'] for t in d['sensitivity'])
        d['stable']=stable;d['linkStable']=linkstable
        d['action']='保留'
        if d['flag']:
            d['action']='标疑保留'
            if d['state']=='支持':d['action']='标疑但优先保护'
            if stable and d['state']=='弱响应':d['action']='弱响应复核'
        d['decision']='沿用原连接'
        if d['link']=='候选路径响应更稳定':
            d['decision']='原连接降为待核'
        if linkstable and d['link']=='原父路径响应更稳定':
            d['decision']='倾向原路径'
    return data,details

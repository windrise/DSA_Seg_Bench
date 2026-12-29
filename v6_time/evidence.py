"""Fixed t52, 63 frames. Every threshold uses pixels or raw grayscale levels.
The two presence controls replay the identical preselected sampling sites.
No temporal decision can alter geometry, ancestry or the original score maps.
"""
from track import *
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter1d, distance_transform_edt
import numpy as np
from collections import Counter

NEAR=[49,50,51,53,54,55]
OTHER=list(range(32,43))
REPLAY=[list(range(6)),list(range(7,13))]
def fields(p,rows,mask):
    P=[];N=[];R=[];index={};s=0
    for b in sorted(p):
        x=np.asarray(p[b],dtype='f')
        l=np.r_[0,np.cumsum(np.linalg.norm(np.diff(x,axis=0),axis=1))]
        q=np.stack([np.interp(np.linspace(0,l[-1],max(2,1+round(float(l[-1])))),l,j) for j in x.T],axis=1)
        n=np.gradient(gaussian_filter1d(q,1.7,axis=0,mode='nearest'),axis=0)[:,::-1]*[1,-1]
        n/=np.maximum(.01,np.linalg.norm(n,axis=1,keepdims=True))
        P.append(q); N.append(n);R.extend([float(rows[b]['mean_radius_px'])]*len(q))
        index[b]=np.arange(s,s+len(q));s+=len(q)
    x=np.vstack(P).astype('f'); n=np.vstack(N).astype('f'); r=np.array(R,'f')
    d=(1+1.4*r)[:,None]*n
    wings=np.stack([-d,np.zeros_like(d),d],axis=1)
    shift=(4+4*r)[:,None]*n
    # For each side choose the first clear triplet using the original tree only.
    # Sites are frozen across time. Never search for a dark centre in a new frame.
    dist=distance_transform_edt(~mask)
    offsets=np.tile(wings[:,None],(1,3,1,1))
    clear=np.zeros((len(x),3),bool)
    for mult in (1.,1.5,2.):
        for side in (-1,1):
            alt=wings+mult*side*shift[:,None]
            pts=x[:,None]+alt
            ok=(~clear[:,side+1])&((pts>=2)&(pts<=509)).all((1,2))&(interp(dist,pts).min(-1)>4)
            offsets[ok,side+1]=alt[ok]
            clear[ok,side+1]=True
    return x,index,offsets,clear,r

def measure(im,y,ofs,valid,clear):
    pts=y[:,None,None]+ofs
    inside=((pts>=2)&(pts<=509)).all((2,3))
    control=clear&inside
    good=valid&inside[:,1]&control.any(axis=1)
    v=interp(im.astype('f'),pts)
    raw=np.minimum(v[...,0],v[...,2])-v[...,1]
    paired=(raw*control).sum(axis=1)/np.maximum(1,control.sum(axis=1))
    val=np.c_[raw[:,1],raw[:,1]-paired]
    val[~good]=np.nan
    return val

def observe(frames,p,rows,m,get):
    x,ix,ofs,clear,r=fields(p,rows,m)
    scores=np.full((63,len(x),2),np.nan,'f')
    replay=np.full((2,6,len(x),2),np.nan,'f')
    checks={}
    for t in range(15,63):
        if t==52:continue
        y,e,e2,d=tracks(x,get,t,pivot(t))
        keep=(e<2.5)&(e2<3)&(d<3)
        checks[t]=[round(float(v),3) for v in (np.median(e),np.median(e2),np.median(d),keep.mean())]
        scores[t]=measure(frames[t],y,ofs,keep,clear)
        if t in NEAR:
            j=NEAR.index(t)
            for k,w in enumerate(REPLAY):
                replay[k,j]=measure(frames[w[j]],y,ofs,keep,clear)
    return scores,replay,x,ix,r,checks

def trace(values,idx,minimum=7):
    out={}
    if len(idx)<minimum:return out
    sub=values[:,idx,:]
    for t in np.flatnonzero(np.isfinite(sub[...,0]).sum(axis=1)>=max(minimum,.35*len(idx))):
        v=sub[t]
        v=v[np.isfinite(v[:,0])]
        c,g=np.median(v,axis=0)
        frac=np.mean(v[:,0]>0)
        out[int(t)]=(round(float(c),3),round(float(g),3),round(float(frac),3),len(v),bool(c>0 and g>0 and frac>.60))
    return out

def vote(win,data):
    tests=[data[t][-1] for t in win if t in data]
    return [sum(tests),len(tests)]

def persistent(z):
    for t in sorted(z):
        if z[t][-1] and any(j in z and z[j][-1] for j in (t+1,t+2)):
            return t

def part(q):
    if len(q)<12:return np.array([],int)
    k=min(6,len(q)//5)
    return q[k:-k]

def describe(z,rv):
    v,n=vote(NEAR,z);w,k=vote(OTHER,z)
    for u in rv:
        if [i for i in range(6) if i in u]!=[i for i,t in enumerate(NEAR) if t in z]:
            raise RuntimeError('replay support mismatch')
    early=[vote(range(6),u)[0] for u in rv]
    strong=n>=3 and v/n>=.75 and max(early)/n<=.25
    cross=k>=3 and w/k>=.67
    state='不足' if n<3 else '支持' if strong and cross else '弱响应' if v*4<=n and k>=3 and w*3<=k else '待核'
    return dict(state=state,votes=v,n=n,early=early,other=[w,k],onset=persistent(z),
                series=[z[i][0] if i in z else None for i in range(63)])

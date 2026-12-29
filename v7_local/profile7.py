"""Targeted V6 refinement. Coordinates are (x,y), frame numbers zero-based.
Reference proposes a cut. Two temporal windows test the same sites, not the reference.
"""
import numpy as np
from scipy.ndimage import gaussian_filter,gaussian_filter1d
from track import tracks,pivot,interp
from evidence import NEAR,OTHER

def need(state,msg):
    if not state:raise ValueError(msg)

def normal(q):
    n=np.gradient(gaussian_filter1d(q.astype('f'),1.7,axis=0,mode='nearest'),axis=0)[:,::-1]*[1,-1]
    return n/np.maximum(.01,np.linalg.norm(n,axis=1,keepdims=True))

def sample(im,x,n,width):
    h=width*n
    return np.minimum(interp(im,x+h),interp(im,x-h))-interp(im,x)

def contrast(images,get,q,width,region=slice(None)):
    x=q.astype('f');n=normal(q)
    ans={}
    for win,name in ((NEAR,'near'),(OTHER,'other'),([52],'ref')):
        values={}
        for t in win:
            if t==52:y=x; ok=np.ones(len(x),bool)
            else:
                y,e,e2,d=tracks(x,get,t,pivot(t))
                ok=(e<2.5)&(e2<3)&(d<3)
            ok &= ((y>=width)&(y<511-width)).all(axis=1)
            ok=ok[region]
            if ok.sum()<max(2,len(ok)*.50):continue
            raw=sample(images[t],y,n,width)[region][ok]
            values[t]=round(float(np.median(raw)),3)
        v=list(values.values())
        ans[name]=dict(n=len(v),positive=sum(i>0 for i in v),
                        median=round(float(np.median(v)),2) if v else None,values=values)
    return ans

def strong(obj):
    return all(z['n']>=3 and z['median']>0 and z['positive']*3>=2*z['n'] for z in (obj['near'],obj['other']))
def weak(obj):
    return all(z['n']>=3 and z['median']<0 and z['positive']*3<=z['n'] for z in (obj['near'],obj['other']))

def worst(q,w=6):
    d=q[w:]-q[:-w]
    unit=d/np.maximum(.001,np.linalg.norm(d,axis=1,keepdims=True))
    z=np.sum(unit[w:]*unit[:-w],axis=1)
    return round(float(np.degrees(np.arccos(np.clip(z,-1,1))).max()),2)

def entrance(im,q):
    widths=[]; errors=[]; center=[]
    for x,y in q:
        col=im[:75,x]
        threshold=np.percentile(col,[10,80]).mean()
        z=np.flatnonzero(np.diff(np.r_[False,col<threshold,False])).reshape(-1,2)
        for i,j in z:
            if i<=y<j and j-i>8:
                widths.append(j-i)
                errors.append((i+j-1)/2-y)
                center.append([int(x),float((i+j-1)/2)])
                break
    need(len(center)>=.9*len(q),'No single broad entrance')
    return dict(width=float(np.median(widths)),offset=float(np.median(errors)),center=center,
                columns=len(center),width_range=[int(min(widths)),int(max(widths))])

def profile(a,get,p,rows):
    images={t:gaussian_filter(a[t].astype('f'),.7) for t in [52]+NEAR+OTHER}
    def scan(q,w=4,region=slice(None)):return contrast(images,get,q,w,region)
    # Only reconsider the V6 conflict requested. The closest existing point must be a
    # legal next step, beyond the hairpin, with a long enough retained outgoing arm.
    cur=int(rows[54]['parent_branch_id']); alt=int(rows[54]['alt_parent_branch_id'])
    need((cur,alt)==(44,134),'unexpected B54 candidates')
    u=p[cur]; tip=p[alt][-1]
    gap=np.linalg.norm(u-tip,axis=1)
    j=int(np.argmin(gap))
    need(9<j<=len(u)-8 and 0<gap[j]<=np.sqrt(2),'no adjacent attachment')
    old=scan(u[1:j-4]);tail=scan(u[j:])
    route=np.vstack([p[alt],u[j:]])
    joint=scan(np.vstack([p[alt][-8:],u[j:j+8]]),4,slice(6,10))
    turn=[worst(u),worst(route)]
    need(weak(old) and strong(tail) and turn[0]>120 and turn[1]<90,'B54 route unsupported')
    need(all(joint[k]['n'] and joint[k]['median']>0 for k in ['ref','near','other']),'B54 interface unresolved')
    # Independent wide band check before discounting a weak terminal edge.
    ent=entrance(images[52],p[3])
    side=scan(p[3][3:-2],8)
    middle=scan(np.array(ent['center'])[3:-2],11)
    need(weak(side) and ent['width']>=16 and ent['offset']>5 and strong(middle),'B3 rim not established')
    # The reference-frame dark-line suffix is proposed before any window votes.
    q=p[70]
    bi=sample(images[52],q.astype('f'),normal(q),4)
    i=len(q)
    while i and bi[i-1]>0:i-=1
    need(i>=9 and len(q)-i>=6,'no stable B70 cut')
    prefix=scan(q[2:i-2]); suffix=scan(q[i:])
    need(weak(prefix) and strong(suffix),'B70 prefix/suffix contrast unsupported')
    # Probe the actual inter-vessel interval only, excluding the trunk and known suffix.
    k=int(np.argmin(np.linalg.norm(p[53]-q[i],axis=1)))
    joins=[]
    for l in range(max(0,k-4),min(k+5,len(p[53]))):
        b=p[53][l]
        L=round(float(np.linalg.norm(b-q[i])))
        if L<7:continue
        seg=np.linspace(b,q[i],L+1)
        test=scan(seg,4,slice(L//2,-1))
        joins.append(dict(start=b.tolist(),end=q[i].tolist(),test=test,passed=strong(test)))
    need(joins and not any(h['passed'] for h in joins),'review competing bridge evidence')
    return dict(cut44=j,cut70=i,step=round(float(gap[j]),3),turn=turn,entrance=ent,
                probes=dict(B44_old=old,B44_tail=tail,junction=joint,B3=side,midband=middle,
                            B70_head=prefix,B70_tail=suffix),B53=joins)

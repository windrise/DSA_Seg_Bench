"""Evaluate a possible B53 inlet in coordinates relative to its left wall.
The outer interval and the last pixel next to the trunk are scored separately.
"""
import numpy as np
from scipy.ndimage import gaussian_filter
from track import tracks,pivot,interp
from evidence import NEAR,OTHER

def corridor(p):
    """Evaluate a near-horizontal inlet against the ascending y part of the trunk."""
    end=p[70][0]
    center=int(np.median(p[70][1:4,1]))
    target=p[53][np.argmin(abs(p[53][:,1]-(center+1)))]
    if target[0]<=end[0]+5 or center-end[1]!=1:
        raise ValueError('Unexpected projection, not the reviewed bifurcation')
    strip=np.column_stack((end[0]+np.arange(1,6),np.full(5,center)))
    return np.vstack((end,p[70][2],target,strip)).astype('f')

def wall_test(a,p,get):
    q=corridor(p)
    q=np.vstack([q,p[53]]).astype('f')
    records=[]
    for t in [52]+NEAR+OTHER:
        if t==52:z=q
        else:
            z,e,e2,d=tracks(q,get,t,pivot(t))
            if not np.all(((e<2.5)&(e2<3)&(d<3))[:8]):continue
        y0=z[0,1]
        yy=np.arange(-12,12.01,.5)
        chain=z[8:]
        if np.any(np.diff(chain[:,1])<0):
            chain=chain[np.argsort(chain[:,1],kind='stable')]
        c=np.interp(y0+yy,chain[:,1],chain[:,0])
        u=np.arange(-15,7,.2)
        g=interp(gaussian_filter(a[t].astype('f'),.7),
            np.stack([c[:,None]+u[None,:],y0+yy[:,None]+0*u[None,:]],-1))
        strength=-np.gradient(g,axis=1)*np.exp(-.5*((u+6)/3.5)**2)
        edge=c+u[strength.argmax(1)]
        valid=abs(yy-1.5)>3
        curve=np.polyfit(yy[valid],edge[valid],2)
        wall=np.polyval(curve,yy)
        for sigma in [.4,.7,1.1]:
            im=gaussian_filter(a[t].astype('f'),sigma)
            for w in [3,4,5]:
                row=dict(t=t,sigma=sigma,width=w,curve=curve.tolist(),wall_x=round(float(np.polyval(curve,1.5)),2),wall_y=round(float(y0+1.5),2))
                for name,l,h,shift in [('outer',-3,-1,0),('seam',-1,0,0),('neg1',-3,-1,-6),('neg2',-3,-1,6)]:
                    x=np.arange(l,h+.1,.5)
                    y=1+.5*(x+4)/4+shift
                    v=y[:,None]+np.array([-w,0,w])
                    sites=np.stack([np.interp(v,yy,wall)+x[:,None],y0+v],2)
                    val=interp(im,sites)
                    row[name]=round(float(np.median(val[:,[0,2]].min(1)-val[:,1])),3)
                yy2=z[3:8,1]-y0
                u2=z[3:8,0]-np.polyval(curve,yy2)
                v2=yy2[:,None]+np.array([-w,0,w])
                pts=np.stack([np.polyval(curve,v2)+u2[:,None],y0+v2],2)
                val=interp(im,pts)
                raw=val[:,[0,2]].min(1)-val[:,1]
                row['proposed']=[round(float(x),3) for x in raw]
                row['two_px']=round(float(np.median(raw[:2])),3)
                records.append(row)
    return records

def dual(values,times):
    """Both windows must have enough observations, not just a pooled majority."""
    def test(window):
        y=values[np.isin(times,window)]
        return len(y)>=3 and 3*(y>0).sum()>=2*len(y) and np.median(y)>0
    return bool(test(NEAR) and test(OTHER))

def vote(records,key,idx=None):
    passed=0
    for sigma in (.4,.7,1.1):
        for width in (3,4,5):
            subset=[r for r in records if r['sigma']==sigma and r['width']==width and r['t']!=52]
            v=np.array([r[key] if idx is None else r[key][idx] for r in subset])
            passed+=dual(v,np.array([r['t'] for r in subset]))
    return passed

def infer(a,p,get):
    records=wall_test(a,p,get)
    tests={key:vote(records,key) for key in ['outer','seam','neg1','neg2','two_px']}
    base=[r for r in records if r['sigma']==.7 and r['width']==4]
    tests['points']=[vote(records,'proposed',i) for i in range(5)]
    tests['wall']=[base[0]['wall_x'],base[0]['wall_y']]
    tests['valid_frames']=[r['t'] for r in base if r['t']!=52]
    # No inferred edge across the lumen. At most two new points in the proximal strip.
    tests['extend']=(min(tests['points'][:2])>=6 and tests['two_px']>=7 and tests['outer']>=7
                     and max(tests['neg1'],tests['neg2'])<=2)
    return tests,records

def alternatives(a,p,get):
    """Scan short quadratic paths to nearby upstream segments. Never turn these into edges."""
    import warnings
    src=p[70][0]
    curves=[];meta=[]
    u=np.linspace(0,1,32)[:,None]
    for k in (59,201,69):
        for i,target in enumerate(p[k]):
            length=float(np.linalg.norm(target-src))
            if length>27 or length==0:continue
            n=(target-src)[::-1]*[1,-1]/length
            for h in range(-5,6):
                path=src*(1-u)+target*u+4*h*u*(1-u)*n
                if path[:,0].max()>src[0]+1:continue
                curves.append(path);meta.append([k,i,h])
    x=np.stack(curves)[:,6:-5,:].astype('f')
    n=np.gradient(x,axis=1)[:,:,::-1]*[1,-1]
    n/=np.maximum(.01,np.linalg.norm(n,axis=-1,keepdims=True))
    support=[]
    for t in NEAR+OTHER:
        z,e,e2,d=tracks(x.reshape(-1,2),get,t,pivot(t))
        z=z.reshape(x.shape)
        ok=((e<2.5)&(e2<3)&(d<3)).reshape(x.shape[:2])
        img=gaussian_filter(a[t].astype('f'),.7)
        values=[]
        for w in (3,4,5):
            raw=np.minimum(interp(img,z+n*w),interp(img,z-n*w))-interp(img,z)
            raw[~ok]=np.nan
            with warnings.catch_warnings():
                warnings.simplefilter('ignore',RuntimeWarning)
                med=np.nanmedian(raw,axis=1)
            med[ok.mean(1)<.5]=np.nan
            values.append(med)
        support.append(values)
    A=np.array(support)
    passed=np.ones_like(A[0],bool)
    for sub in (A[:len(NEAR)],A[len(NEAR):]):
        count=np.isfinite(sub).sum(0)
        passed &= (count>=3)&((sub>0).sum(0)*3>=count*2)
    report={}
    for k in (59,201,69):
        mask=np.array(meta)[:,0]==k
        report[k]=dict(paths=int(mask.sum()),all_widths=int(passed[:,mask].all(0).sum()),
                       single_width_counts=passed[:,mask].sum(1).tolist())
    return report

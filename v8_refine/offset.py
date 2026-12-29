"""Perturb sampling locations in each tracked frame, holding the wall estimate fixed."""
import numpy as np
from scipy.ndimage import gaussian_filter
from inlet import corridor, vote, interp, tracks, pivot


def stress(a, p, get, result, records):
    tests=[]
    q=corridor(p)
    for dx,dy in [(0,-.5),(0,.5),(-.5,0),(.5,0)]:
        rows=[]
        for t in result['valid_frames']:
            coords=tracks(q,get,t,pivot(t))[0]
            z,y0=coords[3:5],coords[0,1]
            for sig in (.4,.7,1.1):
                im=gaussian_filter(a[t].astype('f'),sig)
                for w in (3,4,5):
                    r=next(r for r in records if r['t']==t and r['width']==w and r['sigma']==sig)
                    yy=z[:,1]-y0+dy
                    v=yy[:,None]+np.array([-w,0,w])
                    x=z[:,0,None]+dx+np.polyval(r['curve'],v)-np.polyval(r['curve'],yy[:,None])
                    val=interp(im,np.stack((x,v+y0),axis=-1))
                    raw=val[:,[0,2]].min(1)-val[:,1]
                    rows.append(dict(t=t,sigma=sig,width=w,two_px=round(float(np.median(raw)),3)))
        tests.append(dict(shift=[dx,dy],two_px=vote(rows,'two_px')))
    return tests

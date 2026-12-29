"""Bidirectional registration for temporal branch evidence at a fixed reference frame."""
import numpy as np
from scipy.ndimage import gaussian_filter as gf, map_coordinates
def interp(im,p):
    return map_coordinates(im,[p[...,1],p[...,0]],order=1,mode="nearest")
def normalize(a):
    lo,hi=np.percentile(a,[.2,99.8])
    return np.clip((a-lo)*160/max(hi-lo,1e-5),-20,180).astype(np.float32)
def grid(hw):
    return np.indices(hw,dtype=np.float32)[::-1].transpose(1,2,0)
def band(a):
    # Remove smooth tissue shading before registration; reduce contrast sensitivity
    v=gf(a,.70)-gf(a,4)
    return (v/np.sqrt(gf(v*v,5)+16.)).astype(np.float32)
def flow(a,b,shift):
    """Reference -> source. Damped, coarse-to-fine local least squares, pixel units."""
    A=band(a);B=band(b); f=None
    for level in (4,2,1):
        if min(a.shape)<level*18 and level>1:continue
        if level==1:x,y=A,B
        else:x,y=[gf(t,.42*level)[::level,::level] for t in [A,B]]
        p=grid(x.shape)
        if f is None:f=np.zeros_like(p)+np.asarray(shift,dtype='f')/level
        else:f=np.stack([2*interp(g,p/2) for g in f.transpose(2,0,1)],axis=-1)
        iy,ix=np.gradient(y)
        for _ in range(6):
            xy=p+f
            d=x-interp(y,xy);u=interp(ix,xy);v=interp(iy,xy)
            w=1/np.sqrt(1+(d/.85)**2)
            blur=lambda z:gf(w*z,3.0)
            xx=blur(u*u)+.005;yy=blur(v*v)+.005;uv=blur(u*v)
            xd=blur(u*d);yd=blur(v*d)
            det=xx*yy-uv*uv
            delta=np.stack(((yy*xd-uv*yd)/det,(xx*yd-uv*xd)/det),axis=-1)
            f=gf(f+np.clip(delta,-1,1)*.78,(1.55,1.55,0))
    return f
def pair(x):
    a,b=x
    def half(k):
        return gf(normalize(k),.85)[::2,::2]
    shift,_=coarse(match_field(a),match_field(b))
    u,v=half(a),half(b)
    f=flow(u,v,shift/2)
    h=flow(v,u,-shift/2)
    return f*2,h*2

def vec(F,p):
    return np.stack([interp(F[...,j],p/2) for j in (0,1)],-1)

from scipy.signal import fftconvolve
def match_field(a):
    x=gf(a.astype('f'),1.6)[::3,::3]
    d=gf(x,2.5)-x
    return np.clip((d-2.5)/10,0,1.5)
def coarse(x,y):
    h,w=x.shape
    r=fftconvolve(y,x[::-1,::-1],mode="same")
    gy,gx=np.mgrid[-(h//2):h//2+1,-(w//2):w//2+1]
    r=r/np.sqrt((x*x).sum()*(y*y).sum()+.001)
    ij=np.unravel_index(np.argmax(r-.00018*(gx**2+gy**2)**.7*(r.max()+.1)), r.shape)
    return np.array([gx[ij],gy[ij]])*3, float(r[ij])

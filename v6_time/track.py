from motion import *
def tracks(xy,get,t,anchor=37):
    f,g=get(52,t)
    a,b=get(52,anchor)
    y=xy+vec(f,xy)
    err=np.linalg.norm(y+vec(g,y)-xy,axis=1)
    mid=xy+vec(a,xy)
    if t!=anchor:
        u,v=get(anchor,t)
        z=mid+vec(u,mid)
        mid2=z+vec(v,z)
    else:
        z=mid
        mid2=mid
    err2=np.linalg.norm(mid2+vec(b,mid2)-xy,axis=1)
    diff=np.linalg.norm(y-z,axis=1)
    return y,err,err2,diff

def pivot(t):
    if 49<=t<=55:return {49:51,50:51,51:50,53:51,54:53,55:53}[t]
    if t==37:return 36
    return 37

def edges():
    return sorted({k for t in range(15,63) if t!=52 for k in
                   ((52,t),(52,pivot(t)),(pivot(t),t))})

from evaluate6 import *

def export_frames(stage,frames,obs,get):
    scores,replay,x,ix,r,checks=obs
    data={}
    for t in OTHER+NEAR:
        # Browser renders isolated valid sampling sites; never join across a rejected point.
        y=x+vec(get(52,t)[0],x)
        buf=io.BytesIO();Image.fromarray(frames[t]).save(buf,'PNG')
        pos={}
        for b,ids in ix.items():
            j=part(ids)
            ok=j[np.isfinite(scores[t,j,0])]
            if len(ok)<max(7,.35*len(j)):continue
            pos[b]=np.rint(10*y[ok]).astype(int).tolist()
        data[t]=dict(img='data:image/png;base64,'+base64.b64encode(buf.getvalue()).decode(),pos=pos)
    html=(stage/'DSA_V6_时序复核.html').read_text()
    require(html.count('const frames={};')==1,'viewer format')
    (stage/'DSA_V6_逐帧复核.html').write_text(html.replace('const frames={};','const frames='+dump(data)+';'))

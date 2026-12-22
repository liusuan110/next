"""Main-view pixel pair evaluation. Side photographs are auxiliary evidence only."""
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
from scipy.optimize import linear_sum_assignment
from .calibrate import BASE, OUT, ROOT, inputs, read_json, save, sha256

def pitch(image):
    # Horizontal periodicity within the main board strip, without using tip labels.
    w,h=image.size
    a=np.array(image.convert('L').crop((w//8,h//3,7*w//8,2*h//3)),float)
    hi=a-gaussian_filter(a,(0,7))
    bands=[]
    for block in np.array_split(hi,3,axis=1):
        values=[]
        for dx in range(26,47):
            left=block[:,:-dx];right=block[:,dx:]
            values.append(float((left*right).mean()/np.sqrt((left**2).mean()*(right**2).mean())))
        j=int(np.argmax(values))
        if j in [0,len(values)-1] or values[j]<.14:raise ValueError(values)
        bands.append([j+26,round(values[j],3)])
    if np.ptp([p for p,_ in bands])>5:raise ValueError(bands)
    return bands

def score(pred, target, scale):
    if len(pred):
        a=np.asarray(pred,float)
        if a.shape!=(len(pred),2,2) or not np.isfinite(a).all():raise ValueError('expected N pairs of xy')
        b=np.asarray(target,float)
        def cost(q):return np.linalg.norm(a[:,None]-q[None,:],axis=3).max(axis=2)/scale
        d=np.minimum(cost(b),cost(b[:,::-1]))
        i,j=linear_sum_assignment(np.where(d<=.5,d,len(target)+1))
        hits=int((d[i,j]<=.5).sum())
    else:hits=0
    return dict(tp=hits,fp=len(pred)-hits,fn=len(target)-hits)

def build():
    data={};private={}
    for item in read_json(BASE/'review_only.json'):
        s=item['case']
        if not s.startswith('T') or s not in inputs():continue
        folder=inputs()[s]
        with Image.open(folder/'v1.png') as im:
            bands=pitch(im);size=im.size
        p=ROOT.parent.parent/item['record']['labelme_v2']
        ref=read_json(p)
        assert size==(ref['imageWidth'],ref['imageHeight'])
        pairs={}
        for t in ref['shapes']:
            if t['label']=='jumper_tip':pairs.setdefault(t['group_id'],[]).append(t['points'][0])
        assert len(pairs)==int(item['record']['wires']) and all(len(t)==2 for t in pairs.values())
        a=list(pairs.values());scale=int(np.median([b[0] for b in bands]))
        assert score(a,a,scale)['tp']==len(a)
        data[s]=dict(pitch_px=scale,strip_pitch_correlation=bands,views=[
            dict(path=str(x.relative_to(ROOT)),sha256=sha256(x)) for x in sorted(folder.glob('*.png'))])
        private[s]=a
    assert len(data)==20 and sum(map(len,private.values()))==79
    save(OUT/'jumpers.json',data);save(OUT/'review_pairs.json',private)
if __name__=='__main__':build()

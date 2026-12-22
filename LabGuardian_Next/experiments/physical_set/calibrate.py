"""RGB only. Approximate seeds read on a 600 px wide preview cropped at y=60."""
from pathlib import Path
import csv,shutil
from collections import defaultdict
import numpy as np
from PIL import Image
from labguardian.cli import ROOT
from labguardian.files import save,sha256,read_json
from labguardian.physical import BANDS,WINDOW,PROFILE,grid_nodes,validate_grid,_fit_row
from experiments.physical_rc.prepare import CONFIG

BASE=ROOT/'runs/physical_set_20261213'
OUT=ROOT/'runs/physical_eval_20261213'
def inputs():
    with (BASE/'cases.csv').open(encoding='utf-8-sig') as f:
        return {r['id']:BASE/'inputs'/r['input_id'] for r in csv.DictReader(f) if r['input_id']}

# Four bands, top to bottom. Horizontal seeds at 10/30/45 or rail 10/25/34.
ys={'01':[30,41,74,119,151,197,231,243],'03':[41,53,92,141,177,226,263,275],'05':[86,96,123,161,190,229,257,267],'06':[77,88,119,161,193,237,268,279],'07':[60,72,102,146,178,222,254,265],'08':[52,63,92,135,166,208,240,251],'09':[59,69,98,139,169,211,242,253],'11':[77,87,114,155,185,227,259,270],'13':[45,54,81,117,144,181,205,215]}
xs={
'01':[[149,348,459],[118,338,504],[114,339,510],[144,353,468]],
'03':[[119,341,462],[84,329,509],[83,328,510],[118,342,464]],
'05':[[135,306,399],[106,297,436],[104,298,440],[132,309,404]],
'06':[[137,329,435],[108,319,477],[110,322,480],[141,335,441]],
'07':[[141,337,444],[110,325,487],[109,325,489],[140,338,447]],
'08':[[143,331,437],[113,321,478],[110,321,483],[139,334,443]],
'09':[[148,330,431],[118,321,474],[115,325,484],[144,338,446]],
'11':[[137,317,416],[107,308,458],[101,311,468],[130,324,427]],
'13':[[158,320,411],[121,303,437],[120,302,438],[155,321,412]]}
slopes={'01':0,'03':.004,'05':-.003,'06':-.017,'07':0,'08':.004,'09':-.01,'11':0,'13':.006}
def fit(k,im):
    g=np.asarray(im.convert('L'))
    holes=[];audit=[]
    for b,band in enumerate(BANDS):
        for row,y in zip(band,np.linspace(*ys[k][b*2:b*2+2],len(band))):
            x=np.array(xs[k][b])
            bounds=(np.column_stack([x,y+60+slopes[k]*(x-300)])+.5)*6.72-.5
            try:
                points,diag=_fit_row(g,row,bounds,WINDOW)
                holes.extend(points);audit.append(diag)
            except ValueError as e: print(k,e,flush=True)
    validate_grid(holes,*im.size,WINDOW)
    return holes,audit

def main():
    manifest={'cases':{},'profile_sha256':sha256(CONFIG)}
    for s,p in inputs().items():
        if not s.startswith('B'):continue
        source=p/'v1.png'
        if s in ('B12','B14'):
            old=ROOT/'runs/physical_rc_ready_20261213'
            manifest['cases'][s]=read_json(old/'manifest.json')['cases'][s]
            assert Image.open(source).tobytes()==Image.open(old/s/'public/obs_01_raw.png').tobytes()
            continue
        with Image.open(source) as im:
            try:holes,audit=fit(s[1:],im)
            except ValueError as e:print(s,e,flush=True);continue
            size=im.size
        public=OUT/s/'public';public.mkdir(exist_ok=True,parents=True)
        save(public/'geometry.json',{'holes':holes})
        groups=defaultdict(list)
        for h,v in grid_nodes(WINDOW).items():groups[v].append(h)
        save(public/'postprocess_board.json',{'static_conductive_groups':groups})
        save(public/'known_external.json',{'terminals':[],'identified_objects':[]})
        raw=public/'obs_01_raw.png'
        if raw.exists():raw.unlink()
        shutil.copyfile(source,raw)
        save(public/'views.json',dict(window=WINDOW,input_profile=PROFILE,views=[dict(view_id='v01',width=size[0],height=size[1],sha256=sha256(raw))]))
        save(public.parent/'calibration.json',dict(rows=audit))
        manifest['cases'][s]=dict(storage='project',path=str(public.relative_to(ROOT)),files={x.name:sha256(x) for x in public.iterdir()})
        print(s,len(holes),max(r['check_median_pitch'] for r in audit),flush=True)
    if len(manifest['cases'])!=11:raise ValueError('incomplete registration')
    save(OUT/'manifest.json',manifest)
if __name__=='__main__':main()

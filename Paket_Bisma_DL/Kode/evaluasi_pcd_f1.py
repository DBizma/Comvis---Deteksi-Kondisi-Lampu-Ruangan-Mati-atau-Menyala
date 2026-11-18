import sys, numpy as np, pandas as pd, cv2
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'Paket_Andhika_Lampu'/'Kode'))
from pcd import pcd
from pcd_v2 import pcd_v2
from sklearn.metrics import accuracy_score,f1_score
D=str(ROOT/'Paket_Andhika_Lampu'/'data_proses')
m=pd.read_csv(f'{D}/metadata.csv'); m=m[m.kategori!='pengecoh'].reset_index(drop=True)
y=(m.label=='menyala').astype(int).values
V={'pcd() ROI 50% (P1)':lambda im:pcd(im,roi_top_ratio=0.5),'pcd() ROI 30%':lambda im:pcd(im),
   'gamma adaptif':lambda im:pcd_v2(im,gamma_adaptif=True),'inti jenuh >=20':lambda im:pcd_v2(im,inti_min=20)}
out=[]
for k,f in V.items():
    r=[]
    for fn in m.file:
        im=cv2.imread(f'{D}/raw/{fn}'); mk=f(im); roi=0.5 if '50' in k else 0.3
        r.append(np.count_nonzero(mk[:int(im.shape[0]*roi)])/(int(im.shape[0]*roi)*im.shape[1]))
    r=np.array(r); tr=(m.split=='train').values; te=(m.split=='test').values; va=(m.split=='val').values
    cands=np.unique(r[tr]); best=max(((accuracy_score(y[tr],r[tr]>t),-t,t) for t in cands))[2]
    p=(r>best).astype(int)
    out.append(dict(varian=k,ambang=best,acc_val=accuracy_score(y[va],p[va]),acc_uji=accuracy_score(y[te],p[te]),f1_uji=f1_score(y[te],p[te]),
                    fp=int(((p==1)&(y==0)&te).sum()),fn=int(((p==0)&(y==1)&te).sum())))
    print(out[-1],flush=True)
pd.DataFrame(out).to_csv(Path(__file__).resolve().parents[1]/'hasil'/'hasil_pcd_f1.csv',index=False)

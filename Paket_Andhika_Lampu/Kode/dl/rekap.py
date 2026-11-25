import os
import pandas as pd, numpy as np, glob
from sklearn.metrics import accuracy_score as A, f1_score as F
from scipy.stats import binomtest
pa=pd.read_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'hasil_m3', 'progress3', 'prob_A.csv')); pa=pa[pa.split=='test']
rows=[]
for f in sorted(glob.glob('banding/hasil_*.csv')):
    h=pd.read_csv(f); p=pd.read_csv(f.replace('hasil_','prob_')); t=p[p.split=='test'].merge(pa[['file','A']],on='file'); y=t.y.values; ra=(t.A>.5).values==y
    for (arch,inp,mode),g in h.groupby(['arch','input','mode'],sort=False):
        cols=[c for c in t if c.startswith(f'{arch}_{inp}_{mode}_s')]; e=(t[cols].mean(axis=1)>.5).values
        re=e==y; n01=int((re&~ra).sum()); n10=int((~re&ra).sum())
        rows.append(dict(backbone=arch,input=inp,mode=mode,n_seed=len(cols),acc_seed=g.test_acc.mean(),sd=g.test_acc.std(ddof=0),f1_seed=g.test_f1.mean(),
            ens_acc=A(y,e),ens_f1=F(y,e),salah=int((~re).sum()),val_acc=g.val_acc.mean(),menit_seed=g.menit.max()/1 if mode=='ft' else np.nan,
            p_vs_A=binomtest(n01,n01+n10).pvalue if n01+n10 else 1.0))
r=pd.DataFrame(rows); r.to_csv('banding/rekap.csv',index=False)
pd.set_option('display.width',200); print(r.round(3).to_string(index=False))

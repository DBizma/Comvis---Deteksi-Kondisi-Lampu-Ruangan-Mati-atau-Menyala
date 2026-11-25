import os, sys, json, joblib, numpy as np, pandas as pd
K=os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','..'))  # folder Paket_Andhika_Lampu
sys.path.insert(0,os.path.join(K,'Kode'))
OUT=os.path.join(K,'hasil_m3','progress3')
from tuning_alternatif_m2 import build_model
from sklearn.metrics import accuracy_score,f1_score
t=pd.read_csv(f'{K}/hasil_m2_exif/fitur_pcd_exif.csv'); t=t[t.dipakai].reset_index(drop=True)
cfg=json.load(open(f'{K}/hasil_m2_alternatif/konfigurasi.json')); cols=cfg['columns']
par=json.loads(pd.read_csv(f'{K}/hasil_m2_alternatif/pilihan_parameter.csv').set_index('method').loc['WeightedKNN','params'])
mdl=build_model('WeightedKNN',par,cols)
tr=t.split=='train'; mdl.fit(t.loc[tr,cols],t.target[tr])
p=mdl.predict_proba(t[cols])[:,1]
for s in ['train','val','test']:
    k=t.split==s; print(s, accuracy_score(t.target[k],p[k]>0.5), f1_score(t.target[k],p[k]>0.5))
joblib.dump(dict(model=mdl,columns=cols,params=par),os.path.join(K,'Demo','models','model_A_wknn.joblib'))
pd.DataFrame({'file':t.file,'split':t.split,'y':t.target,'A':p}).to_csv(os.path.join(OUT,'prob_A.csv'),index=False)
# tanpa EXIF (ablation) pakai parameter sama, bobot exif 0
par0=dict(par,exif_weight=0.0); m0=build_model('WeightedKNN',par0,cols).fit(t.loc[tr,cols],t.target[tr]); k=t.split=='test'
print('tanpa exif',accuracy_score(t.target[k],m0.predict(t.loc[k,cols])),f1_score(t.target[k],m0.predict(t.loc[k,cols])))

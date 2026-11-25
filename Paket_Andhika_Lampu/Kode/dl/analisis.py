import os, pandas as pd, numpy as np, json
K=os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','..'))  # folder Paket_Andhika_Lampu
os.chdir(os.path.join(K,'hasil_m3','progress3'))  # baca/tulis CSV hasil Progress 3
from sklearn.metrics import accuracy_score as acc, f1_score as f1, confusion_matrix
from scipy.stats import binomtest
M=pd.read_csv(os.path.join(K,'data_proses','metadata.csv'))
A=pd.read_csv('prob_A.csv'); D=pd.read_csv('prob_mnv2.csv')
d=D.merge(A[['file','A']],on='file').merge(M[['file','kategori','waktu','tirai','label','ruang','nama']],on='file')
for e in ['B','C3']:
    d[f'{e}_ens']=d[[f'mnv2_{e}_s{i}' for i in range(5)]].mean(1)
try:
    E=pd.read_csv('prob_effb0.csv'); d=d.merge(E.drop(columns=['split','y']),on='file')
    for e in ['B','C3']: d[f'eff_{e}_ens']=d[[c for c in E if c.startswith(f'effb0_{e}_s')]].mean(1)
except FileNotFoundError: pass
te=d[d.split=='test'].copy(); va=d[d.split=='val']
P={'A':'A','B':'B_ens','C3':'C3_ens'}
rows=[]
for k,c in P.items():
    p=(te[c]>=.5).astype(int); cm=confusion_matrix(te.y,p)
    rows.append(dict(model=k,acc=acc(te.y,p),f1=f1(te.y,p),TN=cm[0,0],FP=cm[0,1],FN=cm[1,0],TP=cm[1,1],val413_acc=acc(va.y,va[c]>=.5)))
    te[k+'_pred']=p
for pre,e in [('mnv2','B'),('mnv2','C3')]+([('effb0','B'),('effb0','C3')] if 'eff_B_ens' in d else []):
    cs=[c for c in d if c.startswith(f'{pre}_{e}_s')]
    a=[acc(te.y,te[c]>=.5) for c in cs]; f=[f1(te.y,te[c]>=.5) for c in cs]
    rows.append(dict(model=f'{pre} {e} per seed',acc=np.mean(a),f1=np.mean(f),acc_sd=np.std(a),f1_sd=np.std(f),acc_min=min(a),acc_max=max(a),
                     val413_acc=np.mean([acc(va.y,va[c]>=.5) for c in cs])))
    if pre=='effb0':
        c=f'eff_{e}_ens'; rows.append(dict(model=f'effb0 {e} ensemble',acc=acc(te.y,te[c]>=.5),f1=f1(te.y,te[c]>=.5),val413_acc=acc(va.y,va[c]>=.5)))
T=pd.DataFrame(rows); T.to_csv('tabel_utama.csv',index=False); print(T.round(3).to_string())
# per kondisi (foto kelas)
k=te[te.kategori=='kelas']
g=k.groupby(['waktu','tirai','label']).apply(lambda x:pd.Series({m:(x[m+'_pred']==x.y).mean() for m in P}),include_groups=False)
g.to_csv('per_kondisi.csv'); print(g.round(2))
print(te[te.kategori=='closeup'][[m+'_pred' for m in P]].eq(te[te.kategori=='closeup'].y,axis=0).mean())
# mcnemar exact
def mc(a,b):
    ra=te[a+'_pred']==te.y; rb=te[b+'_pred']==te.y; n01=int((ra&~rb).sum()); n10=int((~ra&rb).sum())
    return dict(pasangan=f'{a} vs {b}',hanya_kiri_benar=n01,hanya_kanan_benar=n10,p=binomtest(n01,n01+n10,.5).pvalue if n01+n10 else 1.0)
MC=pd.DataFrame([mc('A','B'),mc('A','C3'),mc('B','C3')]); MC.to_csv('mcnemar.csv',index=False); print(MC)
# overlap salah
w={m:set(te.file[te[m+'_pred']!=te.y]) for m in P}
ov=dict(salah_A=len(w['A']),salah_B=len(w['B']),salah_C3=len(w['C3']),salah_semua=len(w['A']&w['B']&w['C3']),
        hanya_A=len(w['A']-w['B']-w['C3']),hanya_B=len(w['B']-w['A']-w['C3']),hanya_C3=len(w['C3']-w['A']-w['B']),
        B_dan_C3_tidak_A=len((w['B']&w['C3'])-w['A']),voting_salah=int(((te[[m+'_pred' for m in P]].sum(1)>=2).astype(int)!=te.y).sum()))
print(ov); json.dump(ov,open('overlap.json','w'))
vt=(te[[m+'_pred' for m in P]].sum(1)>=2).astype(int); print('voting acc',acc(te.y,vt),f1(te.y,vt))
te['vote_pred']=vt
te.to_csv('prediksi_uji_semua.csv',index=False)
cols=['file','y','A','B_ens','C3_ens','waktu','tirai']
print(te[te.file.isin(w['A']|w['B']|w['C3'])][cols].round(2).sort_values(['y','waktu']).to_string())

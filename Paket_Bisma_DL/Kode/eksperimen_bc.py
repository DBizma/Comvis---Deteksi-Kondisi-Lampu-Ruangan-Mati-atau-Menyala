"""Eksperimen B (citra mentah -> CNN) dan C (citra hasil PCD -> CNN).
MobileNetV2 pretrained ImageNet (Keras). Split tetap: train (tanpa pengecoh) / val sore Andhika / test Fahrezel.
Dua mode: (1) backbone beku + regresi logistik, (2) fine-tune 30 layer teratas, 5 seed."""
import os, sys, json, numpy as np, pandas as pd, cv2
from pathlib import Path
os.environ['TF_CPP_MIN_LOG_LEVEL']='3'
import tensorflow as tf
from tensorflow import keras
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
ROOT = Path(__file__).resolve().parents[2]  # root repo
sys.path.insert(0, str(ROOT / 'Paket_Andhika_Lampu' / 'Kode'))
from pcd import pcd
D = str(ROOT / 'Paket_Andhika_Lampu' / 'data_proses')
OUT = Path(__file__).resolve().parents[1] / 'hasil'
OUT.mkdir(exist_ok=True)
m=pd.read_csv(f'{D}/metadata.csv'); m=m[m.kategori!='pengecoh'].reset_index(drop=True)
y=(m.label=='menyala').astype(int).values
S=224
def load(f): return cv2.imread(f'{D}/raw/{f}')
def inp_raw(img): return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
def inp_roi(img):  # PCD langkah ROI: 30% atas saja
    h=img.shape[0]; return cv2.cvtColor(img[:int(h*0.3)], cv2.COLOR_BGR2RGB)
def inp_mask(img):
    mk=pcd(img); return np.dstack([mk]*3)
def inp_stack(img):  # [V, mask PCD, V ROI-saja] -> 3 kanal
    v=cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[...,2]; mk=pcd(img)
    vr=v.copy(); vr[int(img.shape[0]*0.3):]=0
    return np.dstack([v,mk,vr])
INP={'B_mentah':inp_raw,'C1_roi30':inp_roi,'C2_mask':inp_mask,'C3_V_mask_roi':inp_stack}
cache={}
def X_of(name):
    if name in cache: return cache[name]
    X=np.stack([cv2.resize(INP[name](load(f)),(S,S),interpolation=cv2.INTER_AREA) for f in m.file]).astype('float32')
    cache[name]=X; return X
sp=np.asarray(m.split.astype(str)); tr,va,te=sp=='train',sp=='val',sp=='test'
pre=keras.applications.mobilenet_v2.preprocess_input
def metr(yt,yp): return dict(acc=accuracy_score(yt,yp), f1=f1_score(yt,yp))
rows=[]; preds={}
base=keras.applications.MobileNetV2(input_shape=(S,S,3),include_top=False,weights='imagenet',pooling='avg')
for name in INP:
    X=X_of(name)
    # (1) beku + LR
    F=base.predict(pre(X.copy()),batch_size=32,verbose=0)
    best=None
    for C in [0.01,0.1,1,10]:
        lr=LogisticRegression(C=C,max_iter=5000).fit(F[tr],y[tr]); a=accuracy_score(y[va],lr.predict(F[va]))
        if best is None or a>best[0]: best=(a,C,lr)
    lr=best[2]; p=lr.predict(F[te])
    rows.append(dict(eksperimen=name,mode='beku+LR',C=best[1],val_acc=best[0],**{'test_'+k:v for k,v in metr(y[te],p).items()}))
    preds[(name,'beku')]=p
    print(rows[-1],flush=True)
    # (2) fine-tune
    accs=[];f1s=[];vals=[]
    for seed in range(5):
        tf.keras.utils.set_random_seed(seed)
        b=keras.applications.MobileNetV2(input_shape=(S,S,3),include_top=False,weights='imagenet',pooling='avg')
        b.trainable=False
        i=keras.Input((S,S,3)); x=keras.layers.RandomFlip('horizontal')(i); x=keras.layers.RandomZoom(0.1)(x)
        x=keras.layers.Rescaling(1/127.5,offset=-1)(x); x=b(x,training=False); x=keras.layers.Dropout(0.3)(x); o=keras.layers.Dense(1,activation='sigmoid')(x)
        mdl=keras.Model(i,o)
        yt=y[tr].astype('float32')
        mdl.compile(optimizer=keras.optimizers.Adam(1e-3),loss=keras.losses.BinaryCrossentropy())
        mdl.fit(X[tr],yt,epochs=8,batch_size=16,verbose=0)
        b.trainable=True
        for l in b.layers[:-30]: l.trainable=False
        for l in b.layers:
            if isinstance(l,keras.layers.BatchNormalization): l.trainable=False
        mdl.compile(optimizer=keras.optimizers.Adam(1e-5),loss=keras.losses.BinaryCrossentropy())
        mdl.fit(X[tr],yt,epochs=8,batch_size=16,verbose=0)
        pv=(mdl.predict(X[va],verbose=0)[:,0]>0.5).astype(int); pt=(mdl.predict(X[te],verbose=0)[:,0]>0.5).astype(int)
        r=metr(y[te],pt); accs.append(r['acc']); f1s.append(r['f1']); vals.append(accuracy_score(y[va],pv))
        preds[(name,f'ft{seed}')]=pt
        print(name,seed,vals[-1],r,flush=True)
    rows.append(dict(eksperimen=name,mode='fine-tune (5 seed)',val_acc=np.mean(vals),test_acc=np.mean(accs),test_f1=np.mean(f1s),
                     test_acc_sd=np.std(accs),test_f1_sd=np.std(f1s),test_acc_min=min(accs),test_acc_max=max(accs)))
    print(rows[-1],flush=True)
    pd.DataFrame(rows).to_csv(OUT / 'hasil_BC.csv',index=False)
pr=pd.DataFrame({f'{a}|{b}':v for (a,b),v in preds.items()}); pr.insert(0,'file',m.file[te].values); pr.insert(1,'y',y[te])
pr.to_csv(OUT / 'prediksi_test_BC.csv',index=False)
print('SELESAI')

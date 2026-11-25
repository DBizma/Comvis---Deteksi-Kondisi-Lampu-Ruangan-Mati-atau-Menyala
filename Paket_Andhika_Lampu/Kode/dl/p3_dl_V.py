"""Progress 3 - Eksperimen B (foto mentah -> CNN) dan C (PCD -> CNN, input C3 = [V, mask PCD, V-ROI]).
Pretrained ImageNet, 2 tahap: head saja (8 epoch, lr 1e-3) lalu fine-tune 30 layer atas (8 epoch, lr 1e-5). 5 seed.
Split tetap: latih 240 / val 40 (sore Andhika, ruang 4.13) / uji 130 (Fahrezel). Pengecoh disisihkan."""
import os, sys, numpy as np, pandas as pd, cv2, time
os.environ['TF_CPP_MIN_LOG_LEVEL']='3'
import tensorflow as tf
from tensorflow import keras
from sklearn.metrics import accuracy_score, f1_score
K=os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','..'))  # folder Paket_Andhika_Lampu
sys.path.insert(0, f'{K}/Kode'); from pcd import pcd
D=f'{K}/data_proses'; OUT=os.path.join(K,'hasil_m3','progress3'); os.makedirs(OUT,exist_ok=True)
ARCH=sys.argv[1]  # mnv2 | effb0
SEEDS=range(int(sys.argv[2]) if len(sys.argv)>2 else 5)
m=pd.read_csv(f'{D}/metadata.csv'); m=m[m.kategori!='pengecoh'].reset_index(drop=True)
y=(m.label=='menyala').astype(int).values
S=224
def inp_B(img): return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
def inp_C3(img):
    v=cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[...,2]; mk=pcd(img)
    vr=v.copy(); vr[int(img.shape[0]*0.3):]=0
    return np.dstack([v,mk,vr])
def inp_V(img):
    v=cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[...,2]; return np.dstack([v,v,v])
INP={'V':inp_V}
def X_of(name):
    f=f'{OUT}/X_{name}.npy'
    if os.path.exists(f): return np.load(f)
    X=np.stack([cv2.resize(INP[name](cv2.imread(f'{D}/raw/{fn}')),(S,S),interpolation=cv2.INTER_AREA) for fn in m.file]).astype('uint8')
    np.save(f,X); return X
sp=m.split.astype(str).values; tr,va,te=sp=='train',sp=='val',sp=='test'
def backbone():
    if ARCH=='mnv2':
        b=keras.applications.MobileNetV2(input_shape=(S,S,3),include_top=False,weights='imagenet',pooling='avg'); pre=keras.layers.Rescaling(1/127.5,offset=-1)
    else:
        b=keras.applications.EfficientNetB0(input_shape=(S,S,3),include_top=False,weights='imagenet',pooling='avg'); pre=keras.layers.Identity()
    return b,pre
rows=[]; prob={}
for name in INP:
    X=X_of(name).astype('float32')
    for seed in SEEDS:
        t=time.time(); tf.keras.utils.set_random_seed(seed)
        b,pre=backbone(); b.trainable=False
        i=keras.Input((S,S,3)); x=keras.layers.RandomFlip('horizontal')(i); x=keras.layers.RandomZoom(0.1)(x)
        x=pre(x); x=b(x,training=False); x=keras.layers.Dropout(0.3)(x); o=keras.layers.Dense(1,activation='sigmoid')(x)
        mdl=keras.Model(i,o); yt=y[tr].astype('float32')
        mdl.compile(optimizer=keras.optimizers.Adam(1e-3),loss=keras.losses.BinaryCrossentropy())
        mdl.fit(X[tr],yt,epochs=8,batch_size=16,verbose=0)
        b.trainable=True
        for l in b.layers[:-30]: l.trainable=False
        for l in b.layers:
            if isinstance(l,keras.layers.BatchNormalization): l.trainable=False
        mdl.compile(optimizer=keras.optimizers.Adam(1e-5),loss=keras.losses.BinaryCrossentropy())
        mdl.fit(X[tr],yt,epochs=8,batch_size=16,verbose=0)
        p=mdl.predict(X,verbose=0)[:,0]; prob[f'{ARCH}_{name}_s{seed}']=p
        pv=(p[va]>0.5).astype(int); pt=(p[te]>0.5).astype(int)
        r=dict(arch=ARCH,input=name,seed=seed,val_acc=accuracy_score(y[va],pv),val_f1=f1_score(y[va],pv),
               train_acc=accuracy_score(y[tr],(p[tr]>0.5).astype(int)),test_acc=accuracy_score(y[te],pt),test_f1=f1_score(y[te],pt),menit=(time.time()-t)/60)
        rows.append(r); print(r,flush=True)
        if False: mdl.save(f'{OUT}/model_{ARCH}_{name}_s{seed}.keras')
        pd.DataFrame(rows).to_csv(f'{OUT}/hasil_{ARCH}_V.csv',index=False)
        pr=pd.DataFrame(prob); pr.insert(0,'file',m.file); pr.insert(1,'split',sp); pr.insert(2,'y',y); pr.to_csv(f'{OUT}/prob_{ARCH}_V.csv',index=False)
print('SELESAI',flush=True)

"""Eksperimen C berwarna: PCD + MobileNetV2 tanpa membuang warna. Setup identik p3_dl.py (2 tahap, 5 seed, split sama).
B   : RGB asli (pembanding, dilatih ulang)
C3  : [V, mask PCD, V plafon] (pembanding, dilatih ulang)
CS  : RGB 'disorot' mask PCD: area di luar mask diredupkan (RGB * (0.35 + 0.65*mask_halus)) -> tetap 3 kanal berwarna
BT  : kontrol = B tetapi Conv1 ikut dilatih (seperti C4), untuk memastikan kenaikan C4 berasal dari mask
C4  : RGB + mask PCD sebagai kanal ke-4 (conv pertama diperluas, bobot kanal mask mulai 0 -> awalnya = B)"""
import os, sys, numpy as np, pandas as pd, cv2, time
os.environ['TF_CPP_MIN_LOG_LEVEL']='3'
import tensorflow as tf
from tensorflow import keras
from sklearn.metrics import accuracy_score, f1_score
K=os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
sys.path.insert(0, f'{K}/Kode'); from pcd import pcd
D=f'{K}/data_proses'; OUT=os.path.dirname(os.path.abspath(__file__))+'/out'; os.makedirs(OUT,exist_ok=True)
NAMES=sys.argv[1].split(',') if len(sys.argv)>1 else ['B','C3','CS','C4']
SEEDS=range(5)
m=pd.read_csv(f'{D}/metadata.csv'); m=m[m.kategori!='pengecoh'].reset_index(drop=True)
y=(m.label=='menyala').astype(int).values
S=224
def inp_B(img): return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
def inp_C3(img):
    v=cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[...,2]; mk=pcd(img)
    vr=v.copy(); vr[int(img.shape[0]*0.3):]=0
    return np.dstack([v,mk,vr])
def mask_halus(img):
    mk=cv2.dilate(pcd(img),np.ones((15,15),np.uint8))
    return cv2.GaussianBlur(mk,(0,0),8).astype('float32')/255
def inp_CS(img):
    rgb=inp_B(img).astype('float32'); a=mask_halus(img)[...,None]
    return np.clip(rgb*(0.35+0.65*a),0,255).astype('uint8')
def inp_C4(img): return np.dstack([inp_B(img), pcd(img)])
INP={'BT':inp_B,'B':inp_B,'C3':inp_C3,'CS':inp_CS,'C4':inp_C4}
def X_of(name):
    f=f'{OUT}/X_{name}.npy'
    if os.path.exists(f): return np.load(f)
    X=np.stack([cv2.resize(INP[name](cv2.imread(f'{D}/raw/{fn}')),(S,S),interpolation=cv2.INTER_AREA) for fn in m.file]).astype('uint8')
    np.save(f,X); return X
sp=m.split.astype(str).values; tr,va,te=sp=='train',sp=='val',sp=='test'
def backbone(ch):
    b3=keras.applications.MobileNetV2(input_shape=(S,S,3),include_top=False,weights='imagenet',pooling='avg')
    if ch==3: return b3
    b4=keras.applications.MobileNetV2(input_shape=(S,S,ch),include_top=False,weights=None,pooling='avg')
    for l3,l4 in zip(b3.layers,b4.layers):
        w=l3.get_weights()
        if not w: continue
        if l3.name=='Conv1':
            k=w[0]; w=[np.concatenate([k,np.zeros(k.shape[:2]+(ch-3,)+k.shape[3:],k.dtype)],axis=2)]+w[1:]
        l4.set_weights(w)
    return b4
rows=[]; prob={}
for name in NAMES:
    X=X_of(name).astype('float32'); ch=X.shape[-1]
    for seed in SEEDS:
        t=time.time(); tf.keras.utils.set_random_seed(seed)
        b=backbone(ch); b.trainable=False
        i=keras.Input((S,S,ch)); x=keras.layers.RandomFlip('horizontal')(i); x=keras.layers.RandomZoom(0.1)(x)
        x=keras.layers.Rescaling(1/127.5,offset=-1)(x); x=b(x,training=False); x=keras.layers.Dropout(0.3)(x); o=keras.layers.Dense(1,activation='sigmoid')(x)
        mdl=keras.Model(i,o); yt=y[tr].astype('float32')
        mdl.compile(optimizer=keras.optimizers.Adam(1e-3),loss=keras.losses.BinaryCrossentropy())
        mdl.fit(X[tr],yt,epochs=8,batch_size=16,verbose=0)
        b.trainable=True
        for l in b.layers[:-30]: l.trainable=False
        if ch==4 or name=='BT': b.get_layer('Conv1').trainable=True   # kanal mask (bobot awal 0) hanya bisa belajar bila Conv1 ikut dilatih
        for l in b.layers:
            if isinstance(l,keras.layers.BatchNormalization): l.trainable=False
        mdl.compile(optimizer=keras.optimizers.Adam(1e-5),loss=keras.losses.BinaryCrossentropy())
        mdl.fit(X[tr],yt,epochs=8,batch_size=16,verbose=0)
        p=mdl.predict(X,verbose=0)[:,0]; prob[f'mnv2_{name}_s{seed}']=p
        pv=(p[va]>0.5).astype(int); pt=(p[te]>0.5).astype(int)
        r=dict(input=name,seed=seed,val_acc=accuracy_score(y[va],pv),train_acc=accuracy_score(y[tr],(p[tr]>0.5).astype(int)),
               test_acc=accuracy_score(y[te],pt),test_f1=f1_score(y[te],pt),menit=(time.time()-t)/60)
        rows.append(r); print(r,flush=True)
        mdl.save(f'{OUT}/model_mnv2_{name}_s{seed}.keras')
        pd.DataFrame(rows).to_csv(f'{OUT}/hasil_{"_".join(NAMES)}.csv',index=False)
        pr=pd.DataFrame(prob); pr.insert(0,'file',m.file); pr.insert(1,'split',sp); pr.insert(2,'y',y); pr.to_csv(f'{OUT}/prob_{"_".join(NAMES)}.csv',index=False)
print('SELESAI',flush=True)

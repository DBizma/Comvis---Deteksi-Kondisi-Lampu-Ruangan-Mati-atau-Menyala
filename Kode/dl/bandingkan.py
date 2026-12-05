"""Perbandingan backbone pretrained ImageNet (Keras, bobot storage.googleapis.com) untuk input B (RGB) dan C4 (RGB + mask PCD).
Per seed: tahap 1 head-only (backbone beku, 8 epoch, lr 1e-3) -> prediksi dicatat sebagai mode 'head';
tahap 2 fine-tune 20% lapisan terakhir backbone (BatchNorm tetap beku, 8 epoch, lr 1e-5) -> mode 'ft'.
C4: adaptor konvolusi 1x1 (4->3 kanal) sebelum backbone, awal = identitas RGB, bobot mask = 0, ikut dilatih di kedua tahap.
Augmentasi: flip horizontal + zoom 10%. Split: latih 240 / val 40 / uji 130 (sama dengan P2/P3)."""
import os, sys, time, numpy as np, pandas as pd
os.environ['TF_CPP_MIN_LOG_LEVEL']='3'
import tensorflow as tf
from tensorflow import keras
from sklearn.metrics import accuracy_score, f1_score
HERE=os.path.dirname(os.path.abspath(__file__)); OUT=f'{HERE}/out'; RES=f'{HERE}/banding'; os.makedirs(RES,exist_ok=True)
D=os.path.join(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')), 'data_proses')
ARCH, INPUT = sys.argv[1], sys.argv[2]; SEEDS=range(int(sys.argv[3]) if len(sys.argv)>3 else 5)
m=pd.read_csv(f'{D}/metadata.csv'); m=m[m.kategori!='pengecoh'].reset_index(drop=True)
y=(m.label=='menyala').astype(int).values; sp=m.split.astype(str).values; tr,va,te=sp=='train',sp=='val',sp=='test'
X=np.load(f'{OUT}/X_{INPUT}.npy').astype('float32'); ch=X.shape[-1]; S=224
A=keras.applications; L=keras.layers
def prep(arch):
    if arch=='mnv2': return L.Rescaling(1/127.5,offset=-1)
    if arch=='resnet50': return L.Lambda(lambda x: x[...,::-1]-tf.constant([103.939,116.779,123.68]))
    if arch=='densenet121': return L.Lambda(lambda x: (x/255-tf.constant([.485,.456,.406]))/tf.constant([.229,.224,.225]))
    return L.Identity()  # effb0, convnext_tiny: normalisasi sudah di dalam model
BB={'mnv2':A.MobileNetV2,'effb0':A.EfficientNetB0,'resnet50':A.ResNet50,'densenet121':A.DenseNet121,'convnext_tiny':A.ConvNeXtTiny}
rows=[]; prob={}
for seed in SEEDS:
    t=time.time(); tf.keras.utils.set_random_seed(seed)
    b=BB[ARCH](input_shape=(S,S,3),include_top=False,weights='imagenet',pooling='avg'); b.trainable=False
    i=keras.Input((S,S,ch)); x=L.RandomFlip('horizontal')(i); x=L.RandomZoom(0.1)(x)
    if ch==4:
        k=np.zeros((1,1,4,3),'float32'); k[0,0,:3,:3]=np.eye(3)
        ad=L.Conv2D(3,1,name='adaptor_mask',kernel_initializer=keras.initializers.Constant(k)); x=ad(x)
    x=prep(ARCH)(x); x=b(x,training=False); x=L.Dropout(0.3)(x); o=L.Dense(1,activation='sigmoid')(x)
    mdl=keras.Model(i,o); yt=y[tr].astype('float32')
    def catat(mode):
        p=mdl.predict(X,verbose=0,batch_size=32)[:,0]; prob[f'{ARCH}_{INPUT}_{mode}_s{seed}']=p
        pt=(p[te]>.5).astype(int); pv=(p[va]>.5).astype(int)
        r=dict(arch=ARCH,input=INPUT,mode=mode,seed=seed,n_trainable=int(sum(np.prod(v.shape) for v in mdl.trainable_weights)),
               train_acc=accuracy_score(y[tr],p[tr]>.5),val_acc=accuracy_score(y[va],pv),test_acc=accuracy_score(y[te],pt),test_f1=f1_score(y[te],pt),menit=(time.time()-t)/60)
        rows.append(r); print(r,flush=True)
    mdl.compile(optimizer=keras.optimizers.Adam(1e-3),loss='binary_crossentropy'); mdl.fit(X[tr],yt,epochs=8,batch_size=16,verbose=0)
    catat('head')
    b.trainable=True; n=len(b.layers)
    for l in b.layers[:int(n*0.8)]: l.trainable=False
    for l in b.layers:
        if isinstance(l,L.BatchNormalization): l.trainable=False
    mdl.compile(optimizer=keras.optimizers.Adam(1e-5),loss='binary_crossentropy'); mdl.fit(X[tr],yt,epochs=8,batch_size=16,verbose=0)
    catat('ft')
    pd.DataFrame(rows).to_csv(f'{RES}/hasil_{ARCH}_{INPUT}.csv',index=False)
    pr=pd.DataFrame(prob); pr.insert(0,'file',m.file); pr.insert(1,'split',sp); pr.insert(2,'y',y); pr.to_csv(f'{RES}/prob_{ARCH}_{INPUT}.csv',index=False)
    keras.backend.clear_session()
print('SELESAI',ARCH,INPUT,flush=True)

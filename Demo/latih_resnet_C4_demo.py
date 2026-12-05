"""Latih ulang ResNet50 C4 (RGB + mask, adaptor 1x1 4->3 kanal) (resep sama dengan bandingkan.py) dan simpan untuk demo:
fitur_resnet50_C4_sK.keras (ResNet50 tanpa pooling, input sudah dipreproses caffe) + head_resnet50_C4_sK.npz (bobot Dense)."""
import os, time, numpy as np, pandas as pd
os.environ['TF_CPP_MIN_LOG_LEVEL']='3'
import tensorflow as tf
from tensorflow import keras
from sklearn.metrics import accuracy_score, f1_score
HERE=os.path.dirname(os.path.abspath(__file__)); L=keras.layers
D=os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data_proses')
m=pd.read_csv(f'{D}/metadata.csv'); m=m[m.kategori!='pengecoh'].reset_index(drop=True)
y=(m.label=='menyala').astype(int).values; sp=m.split.astype(str).values; tr,te=sp=='train',sp=='test'
X=np.load(f'{HERE}/out/X_C4.npy').astype('float32'); S=224
P=[]
for seed in range(5):
    t=time.time(); tf.keras.utils.set_random_seed(seed)
    b=keras.applications.ResNet50(input_shape=(S,S,3),include_top=False,weights='imagenet',pooling='avg'); b.trainable=False
    i=keras.Input((S,S,4)); x=L.RandomFlip('horizontal')(i); x=L.RandomZoom(0.1)(x)
    k=np.zeros((1,1,4,3),'float32'); k[0,0,:3,:3]=np.eye(3)
    ad=L.Conv2D(3,1,name='adaptor_mask',kernel_initializer=keras.initializers.Constant(k)); x=ad(x)
    x=L.Lambda(lambda x: x[...,::-1]-tf.constant([103.939,116.779,123.68]))(x); x=b(x,training=False); x=L.Dropout(0.3)(x); d=L.Dense(1,activation='sigmoid'); o=d(x)
    mdl=keras.Model(i,o); yt=y[tr].astype('float32')
    mdl.compile(optimizer=keras.optimizers.Adam(1e-3),loss='binary_crossentropy'); mdl.fit(X[tr],yt,epochs=8,batch_size=16,verbose=0)
    b.trainable=True; n=len(b.layers)
    for l in b.layers[:int(n*0.8)]: l.trainable=False
    for l in b.layers:
        if isinstance(l,L.BatchNormalization): l.trainable=False
    mdl.compile(optimizer=keras.optimizers.Adam(1e-5),loss='binary_crossentropy'); mdl.fit(X[tr],yt,epochs=8,batch_size=16,verbose=0)
    p=mdl.predict(X[te],verbose=0)[:,0]; P.append(p)
    fitur=keras.Model(b.input,b.get_layer('conv5_block3_out').output)
    fitur.save(f'{HERE}/demo_models/fitur_resnet50_C4_s{seed}.keras')
    w,bb=d.get_weights(); ka,ba=ad.get_weights(); np.savez(f'{HERE}/demo_models/head_resnet50_C4_s{seed}.npz',w=w[:,0],b=bb,adaptor_w=ka[0,0],adaptor_b=ba)
    # cek: jalur fitur+head harus sama dengan model penuh
    xp=(X[te][:8]@ka[0,0]+ba)[...,::-1]-np.array([103.939,116.779,123.68],'float32')
    p2=1/(1+np.exp(-(fitur.predict(xp,verbose=0).mean((1,2))@w[:,0]+bb[0])))
    print(seed,'acc',accuracy_score(y[te],p>.5),'selisih cek',np.abs(p2-p[:8]).max(),'menit',(time.time()-t)/60,flush=True)
    keras.backend.clear_session()
e=np.mean(P,0)>.5; print('ENSEMBLE',accuracy_score(y[te],e),f1_score(y[te],e),flush=True)

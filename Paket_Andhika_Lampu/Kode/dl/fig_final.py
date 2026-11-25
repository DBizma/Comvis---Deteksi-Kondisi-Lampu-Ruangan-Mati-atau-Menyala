import os, sys, cv2, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import confusion_matrix
K=os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','..'))  # folder Paket_Andhika_Lampu
sys.path.insert(0,os.path.join(K,'Demo')); sys.path.insert(0,os.path.join(K,'Kode'))
from lampu import Detektor, overlay_cam, overlay_mask
plt.rcParams['font.family']='DejaVu Sans'
R=os.path.join(K,'data_proses','raw')+os.sep
os.makedirs('fig',exist_ok=True)  # gambar ditulis ke ./fig (tidak dikomit)
te=pd.read_csv(os.path.join(K,'hasil_m3','progress3','prediksi_uji_semua.csv')).set_index('file')
det=Detektor()
def panel(files, out):
    fig,ax=plt.subplots(len(files),4,figsize=(13,3.05*len(files)))
    for i,(f,ket) in enumerate(files):
        r=det.prediksi(R+f); bgr=r['bgr']; row=te.loc[f]
        ims=[bgr, overlay_mask(bgr,r['mask']), overlay_cam(bgr,r['cam']['B'],row.B_ens), overlay_cam(bgr,r['cam']['C3'],row.C3_ens)]
        lab='MENYALA' if row.y else 'MATI'
        def hs(p): return 'menyala' if p>=.5 else 'mati'
        tt=[f'{ket} (label {lab})', f'Mask PCD | A: {hs(row.A)} ({row.A:.2f})', f'CAM B: {hs(row.B_ens)} ({row.B_ens:.2f})', f'CAM C: {hs(row.C3_ens)} ({row.C3_ens:.2f})']
        for j in range(4):
            ax[i,j].imshow(cv2.cvtColor(ims[j],cv2.COLOR_BGR2RGB)); ax[i,j].set_title(tt[j],fontsize=11); ax[i,j].axis('off')
    plt.tight_layout(); plt.savefig(out,dpi=130); plt.close()
panel([('fahrezel_kelas3_sore_tutup_menyala_t1_1.jpg','Sore, tirai tutup'),('fahrezel_kelas2_siang_buka_mati_t1_1.jpg','Siang, tirai buka')],'fig/contoh_berhasil.png')
panel([('fahrezel_kelas3_sore_tutup_menyala_t3_1.jpg','Plafon tidak terlihat'),('fahrezel_kelas2_siang_tutup_mati_t4_1.jpg','Foto buram, dinding putih'),('fahrezel_kelas3_sore_buka_menyala_t1_1.jpg','Jendela silau')],'fig/contoh_gagal.png')
cmap=LinearSegmentedColormap.from_list('b',['#FFFFFF','#2F80ED'])
fig,ax=plt.subplots(1,3,figsize=(12,3.8))
for a,(k,c,n) in zip(ax,[('A','A','A: PCD + fitur + KNN'),('B','B_ens','B: foto mentah + CNN'),('C3','C3_ens','C: PCD + CNN')]):
    cm=confusion_matrix(te.y,te[c]>=.5); a.imshow(cm,cmap=cmap,vmin=0,vmax=65)
    for i in range(2):
        for j in range(2): a.text(j,i,cm[i,j],ha='center',va='center',fontsize=20,color='white' if cm[i,j]>35 else 'black')
    a.set_xticks([0,1],['mati','menyala']); a.set_yticks([0,1],['mati','menyala']); a.set_xlabel('prediksi'); a.set_ylabel('label asli'); a.set_title(n,fontsize=12)
plt.tight_layout(); plt.savefig('fig/cm_abc.png',dpi=140); plt.close()

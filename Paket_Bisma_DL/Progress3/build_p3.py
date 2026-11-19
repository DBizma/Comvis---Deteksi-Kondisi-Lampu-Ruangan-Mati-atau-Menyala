import copy, json
import pandas as pd, numpy as np
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.dml import MSO_THEME_COLOR
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE
from pptx.chart.data import CategoryChartData
from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION, XL_LABEL_POSITION
from lxml import etree
SRC='/home/user/p3/Progress2_Lengkap_v5.pptx'; OUT='/home/user/p3/Progress3_Lengkap.pptx'; FIG='/home/user/eksp3/fig/'
exec(open('/home/user/p3/helpers_src.py').read())
WHITE=RGBColor(255,255,255)
def img(s,f,x,y,w=None,h=None):
    return s.shapes.add_picture(FIG+f,Inches(x),Inches(y),Inches(w) if w else None,Inches(h) if h else None)
LIKE=S[1]
def ns(t,pic): return new_slide(t,pic,like=LIKE)
def card(s,x,y,w,h,title,lines,num=None,size=12):
    box(s,x,y,w,h); tx=x+0.2
    if num is not None:
        c=s.shapes.add_shape(MSO_SHAPE.OVAL,Inches(x+0.2),Inches(y+0.18),Inches(0.42),Inches(0.42))
        c.fill.solid(); c.fill.fore_color.theme_color=MSO_THEME_COLOR.TEXT_2; c.line.fill.background(); c.shadow.inherit=False
        text(s,x+0.2,y+0.18,0.42,0.42,str(num),size=12,bold=True,color=WHITE,align=PP_ALIGN.CENTER,anchor=MSO_ANCHOR.MIDDLE); tx=x+0.75
    text(s,tx,y+0.18,w-(tx-x)-0.15,0.42,title,size=13,bold=True,anchor=MSO_ANCHOR.MIDDLE)
    text(s,x+0.2,y+0.75,w-0.4,h-0.85,lines,size=size,bullets=True)
def bignum(s,x,y,w,h,num,cap):
    box(s,x,y,w,h); text(s,x,y+0.15,w,0.6,num,size=26,bold=True,align=PP_ALIGN.CENTER)
    text(s,x+0.15,y+0.8,w-0.3,h-0.85,cap,size=10,align=PP_ALIGN.CENTER)
def src(s,t): text(s,0.5,4.72,9,0.3,t,size=9,color=GRAY)
main=[]; lamp=[]

# 2 target P3
s=ns('Target Progress 3','Bisma'); main.append(s)
table(s,0.5,1.0,9.0,[3.6,1.2,4.2],[
 ['Yang diminta di Progress 3','Status','Hasil'],
 ['Dataset final, pipeline PCD ditetapkan','Selesai','422 foto, PCD plafon 30%'],
 ['Raw image + DL (Eksperimen B)','Selesai','MobileNetV2, akurasi 0,87'],
 ['PCD + DL (Eksperimen C)','Selesai','MobileNetV2, akurasi 0,84'],
 ['Perbandingan dengan PCD + ML (A)','Selesai','A 0,915 tetap tertinggi'],
 ['Contoh berhasil/gagal dan analisis error','Selesai','CAM + per kondisi'],
 ['Prototype/demo awal','Jalan','Aplikasi web lokal'],
],size=11,row_h=0.42)

# 3 dataset & PCD final
s=ns('Dataset dan PCD Final','Andika'); main.append(s)
bignum(s,0.5,1.0,2.2,1.5,'422','foto final (410 dipakai, 12 pengecoh disisihkan)')
bignum(s,0.5,2.7,2.2,1.5,'240 / 40 / 130','latih / validasi / uji, sama seperti Progress 2')
card(s,2.95,1.0,6.55,3.2,'Pipeline PCD yang dikunci',[
 'Ambil 30% atas foto (plafon).',
 'HSV: piksel dengan V ≥ 235 dan S ≤ 75 dianggap terang putih.',
 'Morfologi opening lalu closing untuk buang bintik.',
 'Connected components: bercak terlalu kecil/besar dibuang.',
 'Dipakai di A (9 fitur dari mask) dan di C (mask jadi input CNN).'],size=12)
src(s,'Validasi = foto sore Andika ruang 4.13 (ruang ini tidak ada di data latih). Uji = semua foto Fahrezel.')

# 4 setup B C
s=ns('Setup Eksperimen B dan C','Bisma'); main.append(s)
img(s,'input_bc.png',0.5,0.95,w=9.0)
text(s,0.5,2.95,4.4,1.7,['Model: MobileNetV2 pretrained ImageNet.','Tahap 1: hanya lapisan akhir dilatih (8 epoch).','Tahap 2: 30 lapisan atas ikut dilatih pelan (8 epoch).'],size=12,bullets=True)
text(s,5.1,2.95,4.4,1.7,['Augmentasi: flip kiri-kanan dan zoom 10%.','Diulang 5 seed, dilaporkan rata-rata.','Pembanding: EfficientNetB0 dengan setup sama.'],size=12,bullets=True)

# 5 hasil B C
s=ns('Hasil Eksperimen B dan C','Bisma'); main.append(s)
table(s,0.5,1.0,5.6,[2.4,1.6,1.6],[
 ['Model (5 seed)','Akurasi','F1'],
 ['B: foto asli + MobileNetV2','0,87 ± 0,03','0,87'],
 ['C: PCD + MobileNetV2','0,84 ± 0,02','0,83'],
 ['B: foto asli + EfficientNetB0','0,79 ± 0,03','0,78'],
 ['C: PCD + EfficientNetB0','0,80 ± 0,02','0,80'],
],size=11,row_h=0.45,bold_rows=(1,))
text(s,6.4,1.0,3.1,3.4,['MobileNetV2 lebih baik dari EfficientNetB0.','Di MobileNetV2, input PCD turun 0,03.','Di EfficientNetB0, PCD naik 0,01 (masih dalam variasi seed).','Model dipakai untuk demo: rata-rata 5 seed (B 0,89, C 0,85).'],size=12,bullets=True)
src(s,'Data uji 130 foto. ± = simpangan baku antar seed.')

# 6 perbandingan A B C
s=ns('Perbandingan A, B, C','Fahrezel'); main.append(s)
table(s,0.5,1.0,5.6,[2.6,1.0,1.0,1.0],[
 ['Eksperimen','Akurasi','F1','Val 4.13'],
 ['A: PCD + fitur + KNN','0,915','0,915','1,00'],
 ['B: foto asli + CNN','0,89','0,89','1,00'],
 ['C: PCD + CNN','0,85','0,84','1,00'],
],size=11,row_h=0.45,bold_rows=(1,))
text(s,6.4,1.0,3.1,3.4,['A vs B: beda tidak nyata (McNemar p = 0,61).','A vs C: A nyata lebih baik (p = 0,035).','B vs C: beda tidak nyata (p = 0,26).'],size=12,bullets=True)
src(s,'B dan C = rata-rata probabilitas 5 seed. Val 4.13 = 40 foto ruang yang tidak ada di data latih.')

# 7 pengaruh PCD ke DL
s=ns('Pengaruh PCD pada DL','Bisma'); main.append(s)
table(s,0.5,1.0,5.6,[3.0,1.3,1.3],[
 ['Input MobileNetV2','Akurasi','F1'],
 ['Foto asli berwarna (B)','0,87','0,87'],
 ['Kecerahan V saja (tanpa warna)','0,83','0,83'],
 ['V + mask PCD + V plafon (C)','0,84','0,83'],
 ['Mask PCD saja','0,80','0,82'],
 ['Potongan plafon 30% saja','0,77','0,80'],
],size=11,row_h=0.42,bold_rows=(1,))
text(s,6.4,1.0,3.1,3.6,['Turun paling besar saat warna dibuang (0,87 → 0,83).','Mask PCD hanya menambah 0,01 di atas V saja.','Memotong plafon saja malah paling rendah: CNN juga pakai info dinding, jendela, bayangan.'],size=12,bullets=True)
src(s,'Rata-rata 5 seed, 130 foto uji. Mask saja dan potongan plafon dari Progress 2.')

# 8 per kondisi
s=ns('Akurasi per Kondisi','Fahrezel'); main.append(s)
pk=pd.read_csv('/home/user/eksp3/per_kondisi_ringkas.csv').set_index('kond')
f=lambda x:f'{x:.2f}'.replace('.',',')
rows=[['Kondisi (20 foto)','A','B','C']]+[[k.capitalize(),f(pk.loc[k,'A']),f(pk.loc[k,'B']),f(pk.loc[k,'C3'])] for k in ['pagi buka','pagi tutup','siang buka','siang tutup','sore buka','sore tutup','close-up']]
rows[-1][0]='Close-up (10 foto)'
table(s,0.5,1.0,5.2,[2.2,1.0,1.0,1.0],rows,size=11,row_h=0.4)
text(s,6.0,1.0,3.5,3.6,['Paling sulit: siang tirai tutup (C 0,70, B 0,85).','Siang tutup + lampu mati: C salah 4 dari 10. Ada lampu dekoratif di tepi plafon yang menyala dan cahaya koridor dari pintu kaca.','A paling stabil karena ada EXIF (ISO, shutter).'],size=12,bullets=True)

# 9 contoh berhasil
s=ns('Contoh Berhasil','Andika'); main.append(s)
img(s,'contoh_berhasil.png',0.9,0.92,h=3.75)
src(s,'CAM: bagian terang kehijauan = area yang paling dipakai model untuk memutuskan.')

# 10 contoh gagal
s=ns('Contoh Gagal','Andika'); main.append(s)
img(s,'contoh_gagal.png',0.5,0.92,h=3.75)
text(s,6.0,1.0,3.5,3.7,['Plafon tidak terfoto: tidak ada bukti lampu, semua model salah.','Foto buram dinding putih: B tertipu terangnya dinding.','Jendela silau: A benar, tapi mask ikut ambil jendela (benar karena kebetulan).','5 foto salah di semua model.'],size=11,bullets=True)

# 11 demo
s=ns('Demo Awal','Bisma'); main.append(s)
img(s,'demo_crop.png',0.4,0.92,w=5.6)
text(s,6.0,1.0,3.5,3.7,['Aplikasi web lokal (Gradio), jalan di laptop.','Unggah 1 foto → hasil A, B, C + mask PCD + CAM.','Keputusan akhir: suara terbanyak 3 model (uji: 0,92).','Catatan: foto dari WhatsApp kehilangan EXIF, A turun ke 0,81.'],size=11,bullets=True)

# 12 rencana final
s=ns('Rencana Menuju Final','Bisma'); main.append(s)
card(s,0.5,1.0,2.9,3.4,'Eksperimen',['Uji tambahan dengan foto baru di ruang lain.','Ablasi PCD di A (tanpa ROI, tanpa morfologi).'],num=1,size=11)
card(s,3.55,1.0,2.9,3.4,'Demo',['Live demo dengan foto langsung dari HP.','Tampilkan peringatan bila EXIF tidak ada.'],num=2,size=11)
card(s,6.6,1.0,2.9,3.4,'Luaran',['Laporan LaTeX, repo GitHub, dataset publik.','Satukan kode A, B, C dan demo di branch utama.'],num=3,size=11)

# ===== lampiran
def ls(t):
    s=ns(t,'Lampiran'); lamp.append(s); set_text(shape(s,'PIC teks'),'Lampiran'); return s
s=ls('Cara Membaca CAM')
text(s,0.5,1.0,9.0,3.5,['CAM (Class Activation Map) = peta bagian foto yang paling mendorong keputusan CNN.','Dihitung dari peta fitur terakhir MobileNetV2 (7×7) dikali bobot lapisan akhir, lalu diperbesar ke ukuran foto.','Terang kehijauan = sangat dipakai. Gelap = hampir tidak dipakai.','Contoh baik: CAM jatuh di lampu plafon. Contoh buruk: CAM jatuh di dinding atau jendela.'],size=13,bullets=True)
s=ls('Confusion Matrix A, B, C')
img(s,'cm_abc.png',0.5,1.0,w=9.0)
src(s,'130 foto uji (65 mati, 65 menyala). B dan C = rata-rata probabilitas 5 seed.')
s=ls('Hasil per Seed')
h=pd.read_csv('/home/user/eksp3/hasil_mnv2.csv'); hv=pd.read_csv('/home/user/eksp3/hasil_mnv2_V.csv'); he=pd.read_csv('/home/user/eksp3/hasil_effb0.csv')
rows=[['Seed','B MNV2','C MNV2','V saja MNV2','B EffB0','C EffB0']]
for sd in range(5):
    g=lambda d,i:f(d[(d.input==i)&(d.seed==sd)].test_acc.iloc[0])
    rows.append([str(sd),g(h,'B'),g(h,'C3'),g(hv,'V'),g(he,'B'),g(he,'C3')])
table(s,0.5,1.0,9.0,[1.0,1.6,1.6,1.6,1.6,1.6],rows,size=11,row_h=0.42)
src(s,'Akurasi uji 130 foto per seed. Variasi antar seed sampai 0,07, jadi beda < 0,03 belum bisa disebut nyata.')
s=ls('Uji McNemar dan Voting')
table(s,0.5,1.0,6.0,[2.0,1.4,1.4,1.2],[['Pasangan','Hanya kiri benar','Hanya kanan benar','p'],['A vs B','9','6','0,61'],['A vs C','12','3','0,035'],['B vs C','13','7','0,26']],size=11,row_h=0.42)
text(s,0.5,2.9,9.0,1.6,['McNemar hanya melihat foto yang hasilnya beda antara dua model. p < 0,05 = beda nyata.','Voting 3 model (A, B, C): akurasi 0,92, F1 0,92. Salah 10 foto (A sendiri 11).','Salah A 11, B 14, C 20. Yang salah di ketiganya 5 foto.'],size=12,bullets=True)
s=ls('Ketergantungan A pada EXIF')
table(s,0.5,1.0,5.0,[3.0,1.0,1.0],[['Kondisi','Akurasi','F1'],['A dengan EXIF','0,915','0,915'],['A, EXIF diisi median (foto tanpa EXIF)','0,81','0,83'],['A dilatih tanpa EXIF','0,85','0,85']],size=11,row_h=0.42)
text(s,5.8,1.0,3.7,3.5,['EXIF = data kamera (ISO, shutter) yang tersimpan di file foto.','Foto kirim lewat WhatsApp atau tangkapan layar biasanya tanpa EXIF.','Untuk demo, B lebih aman bila EXIF hilang.'],size=12,bullets=True)

text(S[0],0.55,0.55,4.5,0.4,'Progress 3  |  Kelompok 9  |  PCD & Visi Komputer',size=12,color=WHITE)
# ===== susun
keep_title=S[0]; thanks=S[14]; lamp_hdr=S[15]
order=[keep_title]+main+[thanks,lamp_hdr]+lamp
lst=p.slides._sldIdLst; sl=list(lst); m={}
for sid,sl_ in zip(sl,list(p.slides)): m[id(sl_)]=sid
keep=set(id(x) for x in order)
for sid,sl_ in zip(sl,list(p.slides)):
    if id(sl_) not in keep:
        rId=sid.get('{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id'); p.part.drop_rel(rId); lst.remove(sid)
for x in order:
    e=m[id(x)]; lst.remove(e); lst.append(e)
def rep(shapes,a,b):
    for sh in shapes:
        if sh.has_text_frame:
            for para in sh.text_frame.paragraphs:
                for r in para.runs: r.text=r.text.replace(a,b)
rep(thanks.shapes,'Progress 3','Final')
for lay in p.slide_layouts: rep(lay.shapes,'Progress 2','Progress 3')
for x in (keep_title,): rep(x.shapes,'Progress 2','Progress 3')
for i,x in enumerate(order,1):
    for sh in x.shapes:
        if sh.name.startswith('Slide Number') and sh.has_text_frame and sh.text_frame.paragraphs[0].runs:
            sh.text_frame.paragraphs[0].runs[0].text=str(i)
p.core_properties.title='Progress 3 - Deteksi Kondisi Lampu Ruangan'
p.save(OUT); print('saved',len(order))

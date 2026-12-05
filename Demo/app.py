"""Demo awal deteksi kondisi lampu ruangan. Jalankan: python app.py lalu buka http://127.0.0.1:7860"""
import glob, os, cv2
import gradio as gr
from lampu import Detektor, overlay_cam, overlay_mask, baca_foto, DIR

det = Detektor()
NAMA = {'A': 'A: PCD + fitur + WeightedKNN', 'B': 'B: foto mentah + ResNet50', 'C': 'C: foto + mask PCD + ResNet50'}


def rgb(x):
    return cv2.cvtColor(x, cv2.COLOR_BGR2RGB)


def jalan(path):
    if path is None:
        return None, None, None, None, ''
    abu = cv2.cvtColor(baca_foto(path)[0], cv2.COLOR_BGR2GRAY)
    if abu.std() < 8 or abu.mean() < 10:   # gambar hampir polos / hitam, bukan foto ruangan
        return None, None, None, None, '**Foto tidak valid.** Gambar hampir polos atau terlalu gelap, unggah foto ruangan.'
    r = det.prediksi(path)
    baris = []
    for k in ['A', 'B', 'C']:
        p = r['prob'][k]
        baris.append([NAMA[k], 'MENYALA' if p >= 0.5 else 'MATI', f'{p:.2f}'])
    ada_exif = bool(r['iso'] and r['shutter'])
    if ada_exif:   # data uji: voting 3 model 0,946
        nyala, aturan = sum(r['prob'][k] >= 0.5 for k in r['prob']) >= 2, 'suara terbanyak 3 model'
    else:          # tanpa EXIF model A turun ke 0,81, jadi pakai model terbaik saja (B ResNet50, uji 0,954)
        nyala, aturan = r['prob']['B'] >= 0.5, 'model B (foto tanpa EXIF, model A kurang andal)'
    info = (f"Keputusan akhir ({aturan}): **{'MENYALA' if nyala else 'MATI'}**  \n"
            f"EXIF: ISO {r['iso'] or '-'}, shutter {r['shutter'] or '-'} s")
    if 0.35 <= r['prob']['B'] <= 0.65:   # model ragu, misalnya bukan foto ruangan atau plafon tidak terlihat
        info += '  \n**Model ragu.** Coba foto ruangan yang plafon dan lampunya terlihat.'
    return (baris, rgb(overlay_mask(r['bgr'], r['mask'])), rgb(overlay_cam(r['bgr'], r['cam']['B'], r['prob']['B'])),
            rgb(overlay_cam(r['bgr'], r['cam']['C'], r['prob']['C'])), info)


contoh = sorted(glob.glob(os.path.join(DIR, 'contoh', '*.jpg')))
with gr.Blocks(title='Deteksi Lampu Ruangan') as demo:
    gr.Markdown('# Deteksi Kondisi Lampu Ruangan: Mati atau Menyala\nUnggah foto ruang kelas (foto asli dari HP supaya EXIF terbaca).')
    with gr.Row():
        foto = gr.Image(type='filepath', label='Foto ruangan', height=360)
        with gr.Column():
            tabel = gr.Dataframe(headers=['Model', 'Prediksi', 'Prob. menyala'], label='Hasil')
            info = gr.Markdown()
    with gr.Row():
        m = gr.Image(label='Mask PCD (hijau) + batas ROI 30% (biru)')
        cb = gr.Image(label='CAM model B')
        cc = gr.Image(label='CAM model C')
    if contoh:
        gr.Examples(contoh, inputs=foto, examples_per_page=len(contoh))
    foto.change(jalan, foto, [tabel, m, cb, cc, info])

if __name__ == '__main__':
    demo.launch()

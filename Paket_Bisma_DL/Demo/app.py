"""Demo awal deteksi kondisi lampu ruangan. Jalankan: python app.py lalu buka http://127.0.0.1:7860"""
import glob, os, cv2
import gradio as gr
from lampu import Detektor, overlay_cam, overlay_mask, DIR

det = Detektor()
NAMA = {'A': 'A: PCD + fitur + WeightedKNN', 'B': 'B: foto mentah + MobileNetV2', 'C3': 'C: PCD (V + mask) + MobileNetV2'}


def rgb(x):
    return cv2.cvtColor(x, cv2.COLOR_BGR2RGB)


def jalan(path):
    if path is None:
        return None, None, None, None, ''
    r = det.prediksi(path)
    baris = []
    for k in ['A', 'B', 'C3']:
        p = r['prob'][k]
        baris.append([NAMA[k], 'MENYALA' if p >= 0.5 else 'MATI', f'{p:.2f}'])
    suara = sum(r['prob'][k] >= 0.5 for k in r['prob'])
    info = (f"Keputusan akhir (suara terbanyak 3 model): **{'MENYALA' if suara >= 2 else 'MATI'}**  \n"
            f"EXIF: ISO {r['iso'] or '-'}, shutter {r['shutter'] or '-'} s")
    return (baris, rgb(overlay_mask(r['bgr'], r['mask'])), rgb(overlay_cam(r['bgr'], r['cam']['B'], r['prob']['B'])),
            rgb(overlay_cam(r['bgr'], r['cam']['C3'], r['prob']['C3'])), info)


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
        gr.Examples(contoh, inputs=foto)
    foto.change(jalan, foto, [tabel, m, cb, cc, info])

if __name__ == '__main__':
    demo.launch()

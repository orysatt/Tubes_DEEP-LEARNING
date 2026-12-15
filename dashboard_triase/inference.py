"""Pemuatan model dan prediksi, mengikuti pipa pelatihan di notebook."""
import os, sys, json, time
from pathlib import Path
os.environ["KERAS_BACKEND"] = "torch"   # tidak perlu memasang TensorFlow
import numpy as np

MODEL_DIR = Path(__file__).parent / "model"
# jika zip diekstrak dengan subfolder tambahan, cari lokasi file konfigurasinya
MODEL_DIR = Path(__file__).parent / "model"
# Cari konfigurasi lokal atau unduh model dari Hugging Face
_cfg = next(MODEL_DIR.rglob("config_prototipe.json"), None)
if _cfg is None:
    from huggingface_hub import snapshot_download
    MODEL_DIR = Path(snapshot_download("trinvtsr/triase-ulasan-model"))
    _cfg = MODEL_DIR / "config_prototipe.json"
else:
    MODEL_DIR = _cfg.parent
sys.path.insert(0, str(MODEL_DIR))
NAMA = {"indo": "IndoBERT (usulan)", "lstm": "BiLSTM (baseline)"}

def model_tersedia():
    return _cfg is not None

def konfigurasi():
    return json.loads((MODEL_DIR / "config_prototipe.json").read_text(encoding="utf-8"))

def bersihkan(teks):
    from preprocessing import normalisasi_slang
    return normalisasi_slang(teks)

def muat(jenis):
    """Kembalikan fungsi: daftar teks mentah -> matriks probabilitas (n, 5)."""
    cfg = konfigurasi()
    if jenis == "indo":
        import torch
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        folder = str(MODEL_DIR / "indobert_terbaik")
        tok = AutoTokenizer.from_pretrained(folder)
        net = AutoModelForSequenceClassification.from_pretrained(folder).eval()
        def prediksi(daftar):
            teks, hasil = [bersihkan(t) for t in daftar], []
            for i in range(0, len(teks), 32):
                x = tok(teks[i:i+32], padding=True, truncation=True,
                        max_length=cfg["bert_max_len"], return_tensors="pt")
                with torch.no_grad():
                    hasil.append(net(**x).logits.softmax(-1).numpy())
            return np.vstack(hasil)
    else:
        import keras
        net = keras.models.load_model(MODEL_DIR / "bilstm_terbaik.keras", compile=False)
        t = json.loads((MODEL_DIR / "bilstm_tokenizer.json").read_text(encoding="utf-8"))["config"]
        indeks = json.loads(t["word_index"])
        buang = str.maketrans({c: " " for c in t["filters"]})
        n, maks = t["num_words"], cfg["bilstm_max_len"]
        def prediksi(daftar):
            x = np.zeros((len(daftar), maks), dtype="int32")
            for i, teks in enumerate(daftar):
                kata = bersihkan(teks).lower().translate(buang).split()
                ids = [indeks.get(k, 1) for k in kata]
                ids = [j if j < n else 1 for j in ids][:maks] or [1]
                x[i, :len(ids)] = ids
            return np.asarray(net.predict(x, batch_size=64, verbose=0))
    return prediksi

def jelaskan(prediksi, teks, kelas, k):
    """LIME: bobot kata terhadap kelas ke-k."""
    from lime.lime_text import LimeTextExplainer
    ex = LimeTextExplainer(class_names=kelas, random_state=42)
    exp = ex.explain_instance(teks, prediksi, labels=[k], num_features=8, num_samples=300)
    return exp.as_list(label=k)

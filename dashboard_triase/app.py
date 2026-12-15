import time
from pathlib import Path
import pandas as pd
import streamlit as st
import inference as inf

DATA = Path(__file__).parent / "data"
st.set_page_config(page_title="Triase Ulasan Penjual", layout="wide")
PRIORITAS = {"Anger": 1, "Fear": 2, "Sadness": 3, "Love": 4, "Happy": 5}
LABEL = {1: "Sangat mendesak", 2: "Mendesak", 3: "Perlu ditindaklanjuti", 4: "Tidak mendesak", 5: "Tidak mendesak"}
KELAS = ["Anger", "Fear", "Happy", "Love", "Sadness"]
WARNA = {"Anger": "red", "Fear": "orange", "Sadness": "blue", "Love": "violet", "Happy": "green"}

@st.cache_resource(show_spinner="Memuat model...")
def muat(jenis):
    return inf.muat(jenis)

def prioritas(emosi, gabung):
    p = PRIORITAS[emosi]
    if gabung and emosi == "Fear":
        p = 1
    return p, LABEL[p]

st.title("Triase ulasan penjual")
st.caption("Klasifikasi lima emosi ulasan e-commerce berbahasa Indonesia untuk menentukan urutan penanganan keluhan.")
with st.sidebar:
    jenis = st.radio("Model", ["indo", "lstm"], format_func=inf.NAMA.get)
    gabung = st.toggle("Gabungkan Anger dan Fear di prioritas 1", value=True,
                       help="Disarankan artikel karena recall Anger IndoBERT baru 0,47.")

t1, t2, t3, t4, t5 = st.tabs(["Cek satu ulasan", "Antrean keluhan", "Kinerja model", "Analisis galat", "Dampak bisnis"])
siap = inf.model_tersedia()
KOSONG = "Model belum ditemukan. Ekstrak model_tersimpan_1.zip ke folder model, lalu muat ulang halaman."

with t1:
    if not siap:
        st.warning(KOSONG)
    else:
        teks = st.text_area("Tulis atau tempel ulasan", "Barang rusak, seller ga respon sama sekali. Kecewa!")
        lime = st.checkbox("Jelaskan kata yang berpengaruh (LIME, lebih lambat)")
        if st.button("Analisis ulasan", type="primary"):
            if not teks.strip():
                st.info("Isi teks ulasan terlebih dahulu.")
            else:
                f = muat(jenis)
                mulai = time.perf_counter()
                prob = f([teks])[0]
                ms = (time.perf_counter() - mulai) * 1000
                k = int(prob.argmax()); emosi = KELAS[k]
                p, label = prioritas(emosi, gabung)
                st.subheader(f":{WARNA[emosi]}[{emosi}] · prioritas {p}, {label.lower()}")
                c1, c2 = st.columns([1, 2])
                c1.metric("Keyakinan", f"{prob[k]:.1%}")
                c1.metric("Waktu proses", f"{ms:.0f} ms")
                c2.bar_chart(pd.DataFrame({"Probabilitas": prob}, index=KELAS), horizontal=True)
                st.caption("Teks setelah normalisasi: " + inf.bersihkan(teks))
                if lime:
                    with st.spinner("Menghitung LIME..."):
                        bobot = inf.jelaskan(f, teks, KELAS, k)
                    st.write(f"Bobot positif mendorong ke {emosi}, bobot negatif menjauhkan.")
                    st.bar_chart(pd.DataFrame(bobot, columns=["Kata", "Bobot"]).set_index("Kata"), horizontal=True)

with t2:
    if not siap:
        st.warning(KOSONG)
    else:
        berkas = st.file_uploader("Unggah ulasan (CSV atau Excel)", type=["csv", "xlsx"])
        if berkas:
            df = pd.read_csv(berkas) if berkas.name.lower().endswith(".csv") else pd.read_excel(berkas)
            kolom = list(df.columns)
            pilih = st.selectbox("Kolom teks ulasan", kolom,
                                 index=kolom.index("Customer Review") if "Customer Review" in kolom else 0)
            maks = len(df)
            n = st.number_input("Jumlah baris yang diproses", 1, maks, min(200, maks)) if maks else 0
            if st.button("Buat antrean", type="primary") and n:
                d = df.dropna(subset=[pilih]).head(int(n)).copy()
                if d.empty:
                    st.info("Kolom yang dipilih kosong.")
                else:
                    with st.spinner("Mengklasifikasikan..."):
                        prob = muat(jenis)(d[pilih].astype(str).tolist())
                    d.insert(0, "Emosi prediksi", [KELAS[i] for i in prob.argmax(1)])
                    d.insert(1, "Keyakinan", prob.max(1).round(3))
                    st.session_state["antrean"] = (d, pilih, jenis)
        if "antrean" in st.session_state:
            d, pilih, dipakai = st.session_state["antrean"]
            d = d.copy()
            d.insert(0, "Prioritas", [prioritas(e, gabung)[0] for e in d["Emosi prediksi"]])
            d = d.sort_values(["Prioritas", "Keyakinan"], ascending=[True, False])
            st.caption(f"Hasil dari {inf.NAMA[dipakai]}.")
            a, b, c = st.columns(3)
            a.metric("Ulasan diproses", len(d))
            b.metric("Perlu dibalas", int((d["Prioritas"] <= 3).sum()))
            c.metric("Prioritas 1", int((d["Prioritas"] == 1).sum()))
            st.bar_chart(d["Emosi prediksi"].value_counts())
            saring = st.multiselect("Tampilkan emosi", KELAS, default=["Anger", "Fear", "Sadness"])
            lihat = d[d["Emosi prediksi"].isin(saring)]
            st.dataframe(lihat[["Prioritas", "Emosi prediksi", "Keyakinan", pilih]], hide_index=True, width="stretch")
            st.download_button("Unduh antrean (CSV)", d.to_csv(index=False).encode("utf-8-sig"), "antrean_keluhan.csv")

with t3:
    st.subheader("Data uji 779 ulasan, rerata dari tiga seed")
    st.dataframe(pd.read_csv(DATA / "tabel4_perbandingan.csv"), hide_index=True, width="stretch")
    st.write("Uji McNemar pada model terpilih: χ²(1) = 18,98, p < 0,001.")
    st.image(str(DATA / "gambar4_kurva_pelatihan.png"), caption="Kurva pelatihan")
    st.subheader("Studi ablasi")
    st.dataframe(pd.read_csv(DATA / "tabel_ablasi.csv"), hide_index=True, width="stretch")
    st.caption("Ablasi IndoBERT hanya memakai satu seed.")
    with st.expander("Hasil per seed"):
        st.dataframe(pd.read_csv(DATA / "hasil_per_seed.csv"), hide_index=True, width="stretch")

with t4:
    st.image(str(DATA / "gambar_confusion_matrix.png"), caption="Confusion matrix model terpilih")
    st.image(str(DATA / "gambar_f1_per_kelas.png"), caption="F1 per kelas model terpilih")
    e = pd.read_csv(DATA / "contoh_salah_prediksi_usulan.csv")
    st.subheader("Contoh salah prediksi IndoBERT")
    asli = st.multiselect("Label asli", KELAS, default=KELAS)
    st.dataframe(e[e["Emotion"].isin(asli)][["Customer Review", "Emotion", "prediksi", "keyakinan", "prediksi_baseline"]],
                 hide_index=True, width="stretch")

with t5:
    st.write("Simulasi waktu triase. Nilai awal mengikuti asumsi artikel dan belum divalidasi pengguna nyata.")
    a, b, c = st.columns(3)
    n = a.number_input("Ulasan per bulan", 100, 1_000_000, 1000, 100)
    porsi = b.slider("Porsi ulasan negatif (%)", 1.0, 100.0, 51.9, 0.1) / 100
    detik = c.slider("Detik membaca per ulasan", 5, 120, 30)
    recall, presisi = (0.9728, 0.9874) if jenis == "indo" else (0.9282, 0.9591)
    negatif = n * porsi
    dibaca = min(n, negatif * recall / presisi)
    st.caption(f"{inf.NAMA[jenis]}: recall {recall}, presisi {presisi} untuk kelompok perlu dibalas.")
    a, b, c = st.columns(3)
    a.metric("Tanpa model", f"{n * detik / 3600:.1f} jam")
    b.metric("Dengan model", f"{dibaca * detik / 3600:.1f} jam", f"-{1 - dibaca / n:.0%}", delta_color="inverse")
    c.metric("Keluhan terlewat per bulan", f"{negatif * (1 - recall):.0f}")
    st.caption("Presisi dianggap tetap walau porsi ulasan negatif diubah, sehingga hasilnya perkiraan kasar.")

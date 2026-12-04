import json
import os
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps

# ============================================================
# KONFIGURASI HALAMAN STREAMLIT
# ============================================================
st.set_page_config(
    page_title="Deteksi Ekspresi Wajah - AI for Education",
    page_icon="🎓",
    layout="wide",
)

IMG_SIZE = (160, 160)
DEFAULT_CLASSES = ["marah", "sedih", "senang"]

# ============================================================
# MUAT MODEL & LABEL (DI-CACHE AGAR CEPAT)
# ============================================================
@st.cache_resource
def load_assets():
    # Muat daftar nama kelas dari class_names.json jika tersedia
    if os.path.exists("class_names.json"):
        with open("class_names.json", "r", encoding="utf-8") as f:
            data = json.load(f)
            if isinstance(data, list):
                class_names = data
            elif isinstance(data, dict):
                class_names = [data[str(i)] for i in range(len(data))]
            else:
                class_names = DEFAULT_CLASSES
    else:
        class_names = DEFAULT_CLASSES

    # Muat kedua model yang telah disimpan tanpa optimizer (compile=False)
    model_cnn = tf.keras.models.load_model("model_cnn_scratch.keras", compile=False)
    model_tl = tf.keras.models.load_model("model_transfer_mobilenetv2.keras", compile=False)
    return model_cnn, model_tl, class_names


def preprocess_image(image: Image.Image) -> np.ndarray:
    """Perbaiki orientasi EXIF, ubah ke RGB, resize ke 160x160 (rentang 0-255)."""
    image = ImageOps.exif_transpose(image).convert("RGB")
    resized = image.resize(IMG_SIZE, Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype="float32")
    return np.expand_dims(arr, axis=0)  # bentuk (1, 160, 160, 3)


def format_result(probs: np.ndarray, class_names: list):
    idx = int(np.argmax(probs))
    label = class_names[idx]
    confidence = float(probs[idx]) * 100
    df_prob = pd.DataFrame({
        "Ekspresi": [c.capitalize() for c in class_names],
        "Probabilitas (%)": [round(float(p) * 100, 2) for p in probs],
    }).set_index("Ekspresi")
    return label, confidence, df_prob


# ============================================================
# ANTARMUKA PENGGUNA (UI)
# ============================================================
st.title("🎓 Klasifikasi Ekspresi Wajah Siswa (AI for Education)")
st.markdown(
    "Aplikasi perbandingan performa **CNN (From Scratch)** dan **Transfer Learning (MobileNetV2)** "
    "untuk mendeteksi ekspresi wajah (**Marah**, **Sedih**, **Senang**) dalam konteks pembelajaran."
)

# Sidebar informasi proyek
with st.sidebar:
    st.header("ℹ️ Informasi Proyek")
    st.write("**Mata Kuliah:** Artificial Intelligence for Education")
    st.write("**Kelas Ekspresi:** Marah, Sedih, Senang")
    st.write("**Ukuran Input Model:** 160 × 160 piksel (RGB)")
    st.divider()
    st.subheader("💡 Tips Pengujian")
    st.info(
        "Gunakan foto wajah yang terlihat jelas dan cukup dekat (close-up/setengah dada) "
        "dengan pencahayaan terang agar fitur mata, alis, dan mulut terbaca optimal."
    )

# Muat model
try:
    cnn_model, tl_model, CLASS_NAMES = load_assets()
except Exception as e:
    st.error(f"Gagal memuat file model: {e}")
    st.stop()

tab1, tab2 = st.tabs(["🔍 Uji Prediksi Gambar", "📊 Perbandingan Evaluasi Model"])

# ============================================================
# TAB 1: PREDIKSI INTERAKTIF
# ============================================================
with tab1:
    input_method = st.radio(
        "Pilih sumber gambar:",
        ["Unggah File Gambar (JPG/PNG)", "Ambil Foto via Kamera"],
        horizontal=True,
    )

    uploaded_img = None
    if input_method == "Unggah File Gambar (JPG/PNG)":
        file = st.file_uploader("Unggah foto wajah...", type=["jpg", "jpeg", "png"])
        if file is not None:
            uploaded_img = Image.open(file)
    else:
        cam = st.camera_input("Ambil foto wajah menggunakan webcam")
        if cam is not None:
            uploaded_img = Image.open(cam)

    if uploaded_img is not None:
        col_img, col_res = st.columns([1, 2])

        with col_img:
            st.image(uploaded_img, caption="Gambar Masukan", use_container_width=True)

        with col_res:
            input_tensor = preprocess_image(uploaded_img)
            probs_cnn = cnn_model.predict(input_tensor, verbose=0)[0]
            probs_tl = tl_model.predict(input_tensor, verbose=0)[0]

            lbl_cnn, conf_cnn, df_cnn = format_result(probs_cnn, CLASS_NAMES)
            lbl_tl, conf_tl, df_tl = format_result(probs_tl, CLASS_NAMES)

            c1, c2 = st.columns(2)
            with c1:
                st.subheader("1️⃣ CNN (From Scratch)")
                st.metric(label="Hasil Prediksi", value=lbl_cnn.upper(), delta=f"Keyakinan: {conf_cnn:.1f}%")
                st.bar_chart(df_cnn)

            with c2:
                st.subheader("2️⃣ Transfer Learning (MobileNetV2)")
                st.metric(label="Hasil Prediksi", value=lbl_tl.upper(), delta=f"Keyakinan: {conf_tl:.1f}%")
                st.bar_chart(df_tl)

            st.success(
                f"**Kesimpulan Prediksi:** Model unggulan (**MobileNetV2**) memprediksi ekspresi wajah "
                f"sebagai **{lbl_tl.upper()}** dengan tingkat keyakinan **{conf_tl:.2f}%**."
            )

# ============================================================
# TAB 2: TABEL RINGKASAN HASIL PELATIHAN
# ============================================================
with tab2:
    st.subheader("Perbandingan Performa pada Data Validasi (32 Gambar)")
    if os.path.exists("tabel_perbandingan.csv"):
        df_comp = pd.read_csv("tabel_perbandingan.csv", index_col=0)
        st.dataframe(df_comp.round(4), use_container_width=True)
    else:
        df_fallback = pd.DataFrame(
            {
                "CNN (From Scratch)": [0.3750, 0.2545, 0.3636, 0.2888, 18.56, 21, 406499, 1.64],
                "Transfer Learning (MobileNetV2)": [0.8750, 0.8952, 0.8727, 0.8753, 40.46, 59, 2261827, 9.20],
            },
            index=[
                "Accuracy",
                "Precision",
                "Recall",
                "F1-Score",
                "Waktu Training (detik)",
                "Total Epoch",
                "Jumlah Parameter",
                "Ukuran Model (MB)",
            ],
        )
        st.dataframe(df_fallback, use_container_width=True)

    st.markdown(
        """
        **Ringkasan Analisis:**
        * **Transfer Learning (MobileNetV2)** unggul jauh dengan akurasi **87,50%** dan F1-Score **0,8753** karena memanfaatkan fitur visual *pre-trained* dari ImageNet.
        * **CNN (From Scratch)** mengalami *overfitting* (akurasi validasi **37,50%**) akibat keterbatasan jumlah dataset latih (178 gambar).
        """
    )
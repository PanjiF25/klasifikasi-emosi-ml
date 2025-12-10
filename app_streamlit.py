import streamlit as st
import cv2
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array
import pandas as pd
import altair as alt

# --- KONFIGURASI HALAMAN ---
st.set_page_config(
    page_title="Analisis Emosi AI",
    page_icon="🧠",
    layout="wide"
)

# --- 1. LOAD MODEL (Di-Cache biar cepet) ---
@st.cache_resource
def load_emotion_model():
    model = load_model('model_emosi_terbaik.h5') # Ganti sesuai nama file modelmu
    return model

try:
    classifier = load_emotion_model()
    # Load Face Detector
    face_classifier = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    # Label Emosi (Sesuaikan urutan folder training)
    class_labels = ['Marah', 'Jijik', 'Takut', 'Senang', 'Netral', 'Sedih', 'Terkejut']
except Exception as e:
    st.error(f"Error loading model: {e}")

# --- FUNGSI DETEKSI ---
def process_image(image_input):
    # Convert ke format OpenCV (BGR / Gray)
    if isinstance(image_input, np.ndarray):
        img = image_input
    else:
        # Jika input dari Streamlit upload/camera (Bytes)
        file_bytes = np.asarray(bytearray(image_input.read()), dtype=np.uint8)
        img = cv2.imdecode(file_bytes, 1)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = face_classifier.detectMultiScale(gray, 1.3, 5)

    results = [] # Untuk menyimpan hasil analisis setiap wajah

    # Loop setiap wajah yang terdeteksi
    for (x, y, w, h) in faces:
        # Gambar kotak di wajah
        cv2.rectangle(img, (x, y), (x+w, y+h), (0, 255, 0), 2)
        
        # Preprocessing
        roi_gray = gray[y:y+h, x:x+w]
        roi_gray = cv2.resize(roi_gray, (48, 48), interpolation=cv2.INTER_AREA)

        if np.sum([roi_gray]) != 0:
            roi = roi_gray.astype('float') / 255.0
            roi = img_to_array(roi)
            roi = np.expand_dims(roi, axis=0)

            # Prediksi (Dapat array probabilitas: [0.1, 0.8, 0.05, ...])
            prediction = classifier.predict(roi)[0]
            
            # Simpan hasil untuk visualisasi
            results.append({
                'box': (x, y, w, h),
                'probabilities': prediction,
                'dominant_emotion': class_labels[prediction.argmax()]
            })

    return img, results

# --- TAMPILAN UTAMA (UI) ---
st.title("🧠 Deteksi Emosi Wajah & Probabilitas")
st.write("Upload gambar atau ambil foto untuk melihat analisis detail probabilitas AI.")

# Pilihan Input
option = st.radio("Pilih Metode Input:", ("Ambil Foto (Webcam)", "Upload File"))

input_image = None

if option == "Ambil Foto (Webcam)":
    input_image = st.camera_input("Ambil foto wajahmu...")
elif option == "Upload File":
    input_image = st.file_uploader("Upload file gambar (JPG/PNG)", type=['jpg', 'png', 'jpeg'])

# --- PROSES ANALISIS ---
if input_image is not None:
    # Proses Gambar
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.info("Sedang memproses...")
        result_img, analysis_results = process_image(input_image)
        
        # Convert BGR ke RGB untuk ditampilkan di Streamlit
        result_img = cv2.cvtColor(result_img, cv2.COLOR_BGR2RGB)
        st.image(result_img, caption="Hasil Deteksi Wajah", use_container_width=True)

    with col2:
        if len(analysis_results) == 0:
            st.warning("Wajah tidak terdeteksi. Coba pencahayaan yang lebih baik.")
        else:
            st.success(f"Terdeteksi {len(analysis_results)} Wajah!")
            
            # Loop untuk setiap wajah yang ditemukan
            for i, res in enumerate(analysis_results):
                st.subheader(f"Analisis Wajah #{i+1}")
                st.write(f"**Emosi Dominan:** :blue[{res['dominant_emotion']}]")
                
                # --- FITUR VISUALISASI PROBABILITAS ---
                # Membuat DataFrame untuk grafik
                df_prob = pd.DataFrame({
                    'Emosi': class_labels,
                    'Probabilitas': res['probabilities']
                })
                
                # Membuat Bar Chart Horizontal
                chart = alt.Chart(df_prob).mark_bar().encode(
                    x=alt.X('Probabilitas', axis=alt.Axis(format='%')),
                    y=alt.Y('Emosi', sort='-x'), # Urutkan dari yang terbesar
                    color=alt.Color('Emosi', legend=None),
                    tooltip=['Emosi', alt.Tooltip('Probabilitas', format='.1%')]
                ).properties(height=300)
                
                st.altair_chart(chart, use_container_width=True)
                
                # Tampilkan data mentah jika perlu (Opsional)
                with st.expander("Lihat Data Angka Mentah"):
                    st.dataframe(df_prob.style.format({'Probabilitas': '{:.2%}'}))
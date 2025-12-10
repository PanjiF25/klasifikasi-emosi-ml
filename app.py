import streamlit as st
import cv2
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array
import pandas as pd
import altair as alt

# --- KONFIGURASI HALAMAN ---
st.set_page_config(
    page_title="AI Emotion Detector Lite",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- CSS CUSTOM UNTUK TAMPILAN LEBIH BERSIH ---
st.markdown("""
    <style>
    .stApp {
        background-color: #f8f9fa;
    }
    h1 {
        color: #2c3e50;
    }
    .stButton>button {
        width: 100%;
    }
    </style>
    """, unsafe_allow_html=True)

# --- LOAD MODEL (CACHE) ---
@st.cache_resource
def load_components():
    # Pastikan file model .h5 ada di folder yang sama
    model = load_model('model_emosi_terbaik.h5') 
    face_classifier = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    labels = ['Marah', 'Jijik', 'Takut', 'Senang', 'Netral', 'Sedih', 'Terkejut']
    return model, face_classifier, labels

try:
    classifier, face_classifier, class_labels = load_components()
except Exception as e:
    st.error(f"Error Loading Model: {e}")

# --- FUNGSI DETEKSI ---
def predict_emotion(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = face_classifier.detectMultiScale(gray, 1.3, 5)
    
    analysis_data = []

    for (x, y, w, h) in faces:
        # Gambar kotak hijau di wajah
        cv2.rectangle(img, (x, y), (x+w, y+h), (46, 204, 113), 3)
        
        roi_gray = gray[y:y+h, x:x+w]
        roi_gray = cv2.resize(roi_gray, (48, 48), interpolation=cv2.INTER_AREA)

        if np.sum([roi_gray]) != 0:
            roi = roi_gray.astype('float') / 255.0
            roi = img_to_array(roi)
            roi = np.expand_dims(roi, axis=0)

            prediction = classifier.predict(roi)[0]
            max_index = prediction.argmax()
            label = class_labels[max_index]
            prob = prediction[max_index] * 100

            # Tambahkan Text Label di Gambar
            text = f"{label}: {prob:.1f}%"
            cv2.putText(img, text, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (46, 204, 113), 2)
            
            # Simpan data untuk grafik
            analysis_data.append({
                "probs": prediction,
                "label": label
            })
    
    return img, analysis_data

# ==========================================
# SIDEBAR MENU (SISA 2 MENU)
# ==========================================
st.sidebar.image("https://cdn-icons-png.flaticon.com/512/2083/2083213.png", width=100)
st.sidebar.title("Menu Deteksi")

pilihan = st.sidebar.radio("Pilih Mode:", [
    "📸 Ambil Foto (Webcam)", 
    "🖼️ Upload Gambar"
])

st.sidebar.markdown("---")

# ==========================================
# MODE 1: AMBIL FOTO (SNAPSHOT)
# ==========================================
if pilihan == "📸 Ambil Foto (Webcam)":
    st.header("📸 Ambil Foto Wajah")
    st.write("Gunakan webcam untuk mengambil foto statis. Lebih ringan dan akurat.")

    # Input Kamera
    image_file = st.camera_input("Klik tombol di bawah untuk jepret")

    if image_file is not None:
        file_bytes = np.asarray(bytearray(image_file.read()), dtype=np.uint8)
        img = cv2.imdecode(file_bytes, 1)
        
        # Proses & Tampilkan
        col_img, col_chart = st.columns([1, 1])
        
        with col_img:
            processed_img, data_analisis = predict_emotion(img.copy())
            st.image(cv2.cvtColor(processed_img, cv2.COLOR_BGR2RGB), caption="Hasil Deteksi", use_container_width=True)
        
        with col_chart:
            if data_analisis:
                st.subheader("📊 Analisis Probabilitas")
                for i, data in enumerate(data_analisis):
                    st.success(f"Wajah #{i+1} Dominan: **{data['label']}**")
                    
                    df = pd.DataFrame({'Emosi': class_labels, 'Persentase': data['probs']})
                    chart = alt.Chart(df).mark_bar().encode(
                        x=alt.X('Persentase', axis=alt.Axis(format='%')),
                        y=alt.Y('Emosi', sort='-x'),
                        color=alt.Color('Emosi', legend=None),
                        tooltip=['Emosi', alt.Tooltip('Persentase', format='.1%')]
                    ).properties(height=250)
                    
                    st.altair_chart(chart, use_container_width=True)
            else:
                st.warning("Wajah tidak terdeteksi. Coba posisikan wajah di tengah.")

# ==========================================
# MODE 2: UPLOAD GAMBAR
# ==========================================
elif pilihan == "🖼️ Upload Gambar":
    st.header("🖼️ Upload File Gambar")
    st.write("Analisis emosi dari file foto yang tersimpan di komputer.")

    uploaded_file = st.file_uploader("Pilih File (JPG/PNG)", type=['jpg', 'png', 'jpeg'])

    if uploaded_file is not None:
        file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
        img = cv2.imdecode(file_bytes, 1)
        
        # Proses & Tampilkan
        col_img, col_chart = st.columns([1, 1])
        
        with col_img:
            processed_img, data_analisis = predict_emotion(img.copy())
            st.image(cv2.cvtColor(processed_img, cv2.COLOR_BGR2RGB), caption="Hasil Analisis", use_container_width=True)
        
        with col_chart:
            if data_analisis:
                st.subheader("📊 Analisis Probabilitas")
                for i, data in enumerate(data_analisis):
                    st.info(f"Wajah #{i+1} Dominan: **{data['label']}**")
                    
                    df = pd.DataFrame({'Emosi': class_labels, 'Persentase': data['probs']})
                    chart = alt.Chart(df).mark_bar().encode(
                        x=alt.X('Persentase', axis=alt.Axis(format='%')),
                        y=alt.Y('Emosi', sort='-x'),
                        color=alt.Color('Emosi', legend=None),
                        tooltip=['Emosi', alt.Tooltip('Persentase', format='.1%')]
                    ).properties(height=250)
                    
                    st.altair_chart(chart, use_container_width=True)
            else:
                st.warning("Wajah tidak terdeteksi pada gambar ini.")
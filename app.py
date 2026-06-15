import streamlit as st
import joblib
import numpy as np

# 1. Muat otak model yang dari Colab
scaler = joblib.load('scaler_ginjal.pkl')
model_rf = joblib.load('model_rf.pkl')
model_svm = joblib.load('model_svm.pkl')
model_lr = joblib.load('model_lr.pkl')

st.title("Sistem Deteksi Penyakit Ginjal")

# 2. Pilihan Model
pilihan = st.selectbox("Pilih Model:", ["Random Forest", "SVM", "Logistic Regression"])

# 3. Form Input Data Pasien
age = st.number_input("Usia")
bmi = st.number_input("BMI")
systolic = st.number_input("Tekanan Darah Sistolik")
diastolic = st.number_input("Tekanan Darah Diastolik")
fbs = st.number_input("Gula Darah Puasa")
creatinine = st.number_input("Serum Creatinine")
bun = st.number_input("BUN Levels")

# 4. Tombol Eksekusi
if st.button("Cek Risiko"):
    # Gabungkan inputan angka dari user
    input_user = np.array([[age, bmi, systolic, diastolic, fbs, creatinine, bun]])
    
    # Normalisasi angkanya agar sama seperti saat di Colab
    input_scaled = scaler.transform(input_user)
    
    # Lakukan prediksi sesuai model yang dipilih
    if pilihan == "Random Forest":
        hasil = model_rf.predict(input_scaled)
    elif pilihan == "SVM":
        hasil = model_svm.predict(input_scaled)
    else:
        hasil = model_lr.predict(input_scaled)
        
    # Tampilkan output
    if hasil[0] == 1:
        st.error("⚠️ Pasien Berisiko Sakit Ginjal")
    else:
        st.success("✅ Pasien Sehat")
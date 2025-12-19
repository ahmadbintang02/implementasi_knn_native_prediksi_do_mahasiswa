import streamlit as st
import pandas as pd
from model import train_and_evaluate_model, predict_batch_data_full
import io

# ----------------------------------------------------------------------------------
# #1. KONFIGURASI APLIKASI DAN FUNGSI UTILITAS
# ----------------------------------------------------------------------------------

# Konfigurasi halaman Streamlit (judul, layout)
st.set_page_config(
    page_title="DSS Prediksi Risiko Putus Kuliah (KNN Syntetic)",
    layout="wide"
)

# Fungsi Utilitas: Menghitung Jam Belajar Minimum (Informasi Tambahan)
def hitung_jam_belajar_minimum(tingkat_kehadiran):
    """Menghitung jam belajar minimum dengan batas 80%."""
    MAX_HOURS = 20.0
    jam = tingkat_kehadiran / 100.0 * MAX_HOURS
    
    if tingkat_kehadiran < 80.0:
        return f"{jam:.1f} Jam (DI BAWAH MINIMUM 80%)"
    return f"{jam:.1f} Jam"

# Fungsi Utilitas: Memuat Model dan Memicu Pelatihan
@st.cache_data(show_spinner="1. Sedang Mencari K Optimal dan Melatih Model...")
def load_model_and_metrics(df):
    """Fungsi yang memanggil engine model.py dan menggunakan caching Streamlit."""
    try:
        # Memanggil fungsi pelatihan utama dari model.py (memicu Preprocessing, Optimasi K, dan Pelatihan)
        metrics, trained_model, scaler, feature_names = train_and_evaluate_model(df, k_manual=None)
        return metrics, trained_model, scaler, feature_names
    except Exception as e:
        # Menangani error dari model.py dan menampilkan pesan di UI
        st.error(f"Gagal memproses data atau melatih model. Pastikan file CSV memiliki kolom: **Nama**, **Tingkat Kehadiran**, **IPS**, **UKM**, dan **Jarak Rumah**.")
        st.caption(f"Error detail: {e}")
        return None, None, None, None

# ----------------------------------------------------------------------------------
# #2. DESAIN UTAMA ANTARMUKA (HEADER & SIDEBAR)
# ----------------------------------------------------------------------------------

st.title("🎓 Sistem Pendukung Keputusan: Risiko Putus Kuliah")
st.markdown("Model KNN Native Sederhana (4 Kriteria, Logika Risiko Mayoritas 3 dari 4)")
st.caption("Kriteria Baik: $\\text{Kehadiran} \\ge 80\\%, \\text{IPS} \\ge 2.8, \\text{UKM} \\le 1, \\text{Jarak Rumah} \\le 10.$")

st.sidebar.header("⚙️ Data & Pengaturan Model")

# File Uploader Tunggal di Sidebar
uploaded_file = st.sidebar.file_uploader(
    "Upload File CSV Data SPK", 
    type="csv",
    key="single_uploader",
    help="Gunakan file dengan 5 kolom: Nama, Tingkat Kehadiran, IPS, UKM, dan Jarak Rumah." 
)

# Inisialisasi variabel
metrics, trained_model, scaler, feature_names = None, None, None, None
df_original = pd.DataFrame() 

# ----------------------------------------------------------------------------------
# #3. PROSES DATA UPLOAD & VALIDASI (Logika Pembacaan Robust)
# ----------------------------------------------------------------------------------

if uploaded_file is not None:
    try:
        file_bytes = uploaded_file.getvalue()
        df_read = None

        #Pembacaan CSV Robust (Mencoba separator koma dan titik koma)
        try:
            df_read = pd.read_csv(io.BytesIO(file_bytes), sep=',')
        except Exception:
            try:
                df_read = pd.read_csv(io.BytesIO(file_bytes), sep=';')
            except Exception:
                # Jika pembacaan gagal, biarkan df_read = None
                pass 

        if df_read is not None:
            df_original = df_read.copy()

            #Validasi Kolom Wajib
            required_cols = ['Nama', 'Tingkat Kehadiran', 'IPS', 'UKM', 'Jarak Rumah']
            
            if not all(col in df_original.columns for col in required_cols):
                 # Menampilkan error jika kolom tidak lengkap
                 missing_cols = set(required_cols) - set(df_original.columns)
                 st.error(f"❌ Gagal Validasi Kolom. Kolom yang tidak ditemukan: {missing_cols}")
            else:
                #Memicu Pelatihan Model (load_model_and_metrics)
                metrics, trained_model, scaler, feature_names = load_model_and_metrics(df_original.copy())

    except Exception as e:
        st.error(f"Gagal memuat atau memproses data secara total: {e}")

# ----------------------------------------------------------------------------------
# #4. OUTPUT HASIL & ANALISIS KINERJA
# ----------------------------------------------------------------------------------

if metrics:
    # Mengambil nilai K optimal dan akurasi dari hasil pelatihan
    K_FINAL = metrics['K_FINAL']
    accuracy_optimal = metrics['Optimal_K_Accuracy']
    
    # Menampilkan hasil optimasi K di Sidebar
    st.sidebar.subheader("Hasil Optimasi K")
    st.sidebar.success(f"K Optimal yang Ditemukan: **K={K_FINAL}**")
    if accuracy_optimal:
        st.sidebar.caption(f"Akurasi CV Terbaik: {accuracy_optimal:.4f}")

    # 4.1 Prediksi Massal (Menggunakan K Optimal)
    results_df = predict_batch_data_full(df_original.copy(), trained_model, scaler, feature_names, k=K_FINAL)
    
    # Membagi output menjadi dua tab
    tab1, tab2 = st.tabs(["📊 Analisis Kinerja Model Internal", "📑 Hasil Prediksi Risiko"])

    with tab1:
        st.header("Analisis Kinerja Internal")
        st.markdown(f"Model dilatih dan dievaluasi dengan **K={K_FINAL}** (hasil optimasi) pada Target Risiko Sintetis (Mayoritas 3 dari 4).")
        
        # Menampilkan Metrik Kinerja (Accuracy, Precision, Recall, F1)
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Akurasi", f"{metrics['Accuracy']:.4f}")
        col2.metric("Presisi", f"{metrics['Precision']:.4f}")
        col3.metric("Panggil Ulang", f"{metrics['Recall']:.4f}")
        col4.metric("F1-Score", f"{metrics['F1-Score']:.4f}")
        
        # Menampilkan Matriks Kebingungan
        st.subheader("Matriks Kebingungan")
        cm = pd.DataFrame(
            metrics['Confusion Matrix'],
            index=['Actual: Risiko Rendah (0)', 'Actual: Risiko Tinggi (1)'],
            columns=['Predicted: Risiko Rendah (0)', 'Predicted: Risiko Tinggi (1)']
        )
        st.dataframe(cm, use_container_width=True)

    with tab2:
        st.header(f"Hasil Prediksi Risiko Mahasiswa (K Optimal: {K_FINAL})")
        
        # Menambahkan kolom informasi Jam Belajar Min.
        results_df['Jam Belajar Min.'] = results_df['Tingkat Kehadiran'].apply(hitung_jam_belajar_minimum)
        
        # Menentukan kolom Jarak Rumah yang akan ditampilkan (untuk konsistensi)
        jarak_col = 'Jarak Rumah' if 'Jarak Rumah' in results_df.columns else 'Jarak Rumah (KM)'

        # Menampilkan Tabel Hasil Akhir
        results_df_display = results_df[['Nama', 'Tingkat Kehadiran', 'IPS', 'UKM', jarak_col, 'Jam Belajar Min.', 'Prediksi Risiko']]
        st.dataframe(results_df_display, use_container_width=True, hide_index=True)
        
        # Menampilkan Ringkasan Jumlah Risiko
        risk_counts = results_df['Prediksi Risiko'].value_counts().rename("Jumlah Mahasiswa")
        st.subheader("Ringkasan Hasil")
        st.dataframe(risk_counts)
        
        st.caption(f"K={K_FINAL} dipilih berdasarkan performa terbaik pada proses Cross-Validation internal.")

else:
    # Pesan default jika file belum di-upload atau ada error
    st.info("⬆️ Silakan **upload file CSV Data SPK** Anda di sidebar (kolom: Nama, Tingkat Kehadiran, IPS, UKM, Jarak Rumah) untuk memulai analisis risiko.")
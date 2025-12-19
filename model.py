import pandas as pd
import numpy as np
import math
from sklearn.model_selection import train_test_split, KFold # Pembagian Data & Cross-Validation
from sklearn.preprocessing import StandardScaler # Feature Scaling
from collections import Counter # Untuk Voting K-NN Native
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix # Metrik Evaluasi

# ----------------------------------------------------------------------------------
# #1. IMPLEMENTASI ALGORITMA K-NN NATIVE (INTI PERHITUNGAN)
# ----------------------------------------------------------------------------------

def euclidean_distance(point1, point2):
    """Fungsi Native: Menghitung jarak Euclidean (MENGGUNAKAN LOOP PYTHON & MATH)."""
    sum_of_squares = 0
    
    # Menghitung selisih kuadrat di setiap dimensi secara iteratif
    for i in range(len(point1)):
        difference = point1[i] - point2[i]
        sum_of_squares += difference**2
        
    # Formula Jarak: Akar kuadrat dari total selisih kuadrat
    return math.sqrt(sum_of_squares)

def k_nearest_neighbors(X_train, y_train, x_test, k):
    """Fungsi Native: Implementasi Logika K-NN (Mencari K terdekat dan Voting)."""
    distances = []
    #Hitung jarak ke semua titik data latih
    for i in range(len(X_train)):
        distance = euclidean_distance(x_test, X_train[i])
        distances.append((X_train[i], distance, y_train[i]))
        
    #Urutkan jarak dan ambil K tetangga terdekat
    distances.sort(key=lambda x: x[1]) 
    neighbors = distances[:k] 
    
    #Voting (menentukan kelas mayoritas)
    neighbor_labels = [neighbor[2] for neighbor in neighbors]
    most_common = Counter(neighbor_labels).most_common(1)
    
    return most_common[0][0]

# ----------------------------------------------------------------------------------
# #2. DATA UNDERSTANDING & FEATURE ENGINEERING (Labeling Risiko Sintetis)
# ----------------------------------------------------------------------------------

# Variabel Global: Daftar kolom fitur yang digunakan
FEATURE_COLS_INDONESIA = ['Tingkat Kehadiran', 'IPS', 'UKM', 'Jarak Rumah']

def create_synthetic_target(df):
    """
    Feature Engineering: Membuat variabel target (DropoutRisk 0 atau 1)
    berdasarkan LOGIKA RISIKO BERSYARAT (Kehadiran sebagai Gating Factor).
    """
    
    # Kriteria Baik Standar:
    df['is_kehadiran_baik'] = np.where(df['Tingkat Kehadiran'] >= 80, 1, 0)
    df['is_ips_baik'] = np.where(df['IPS'] >= 2.8, 1, 0)
    df['is_ukm_baik'] = np.where(df['UKM'] <= 1, 1, 0)
    df['is_jarak_baik'] = np.where(df['Jarak Rumah'] <= 10, 1, 0)
    
    df['good_count'] = df['is_kehadiran_baik'] + df['is_ips_baik'] + df['is_ukm_baik'] + df['is_jarak_baik']
    
    # Jika Kehadiran >= 85% -> Risiko Rendah (0)
    # Jika Kehadiran < 85% -> Gunakan Aturan Mayoritas (Risiko Rendah jika good_count >= 3)
    df['DropoutRisk'] = np.where(df['Tingkat Kehadiran'] >= 80, 0, 
        np.where(df['good_count'] >= 3, 0, 1)
    )
    
    df = df.drop(columns=['is_kehadiran_baik', 'is_ips_baik', 'is_ukm_baik', 'is_jarak_baik', 'good_count'])
    
    return df

# ----------------------------------------------------------------------------------
# #3. DATA PREPROCESSING & STANDARDIZATION
# ----------------------------------------------------------------------------------

def preprocess_data(df_input):
    """Melakukan pembersihan data, normalisasi IPK, imputasi, dan scaling."""
    
    df = df_input.copy()
    
    #Pembersihan Nama Kolom & Drop Kolom 'Nama'
    if 'Nama' in df.columns:
        df = df.drop(columns=['Nama'])

    #Pembersihan String dan Konversi ke Float (Robust)
    def clean_and_convert_float(series):
        series = series.astype(str).str.strip().str.replace(',', '.', regex=False)
        return pd.to_numeric(series, errors='coerce') # Nilai bermasalah diubah menjadi NaN
        
    for col in FEATURE_COLS_INDONESIA:
        if col in df.columns:
            df[col] = clean_and_convert_float(df[col])

    #Imputasi Nilai Hilang (Mengisi NaN dengan Median)
    for col in FEATURE_COLS_INDONESIA:
        if col in df.columns:
            median_val = df[col].median()
            df[col].fillna(median_val, inplace=True)
    
    #Buat Target Sintetis (Wajib setelah data bersih)
    df = create_synthetic_target(df) 
    
    #Scaling Fitur
    X = df[FEATURE_COLS_INDONESIA]
    y = df['DropoutRisk']
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    return pd.DataFrame(X_scaled, columns=X.columns.tolist()), y, scaler, X.columns.tolist()

# ----------------------------------------------------------------------------------
# #4. OPTIMASI HYPERPARAMETER (Pencarian K Optimal)
# ----------------------------------------------------------------------------------

def find_optimal_k(X, y, max_k=11, cv_splits=3):
    """Menggunakan Cross-Validation (KFold) untuk mencari nilai K terbaik."""
    
    X_np = X.values
    y_np = y.values
    
    # Batasan K maksimal
    if len(X_np) < max_k: max_k = len(X_np) - 1
    k_values = [k for k in range(1, max_k + 1) if k % 2 != 0 and k > 0]
    if not k_values: return 1, 0.0

    best_k = 1
    best_avg_accuracy = 0

    # Cross-Validation (KFold Non-Stratified)
    kf = KFold(n_splits=cv_splits, shuffle=True, random_state=42)
    
    for k in k_values:
        total_accuracy = []
        
        for train_index, val_index in kf.split(X_np):
            X_train_fold, X_val_fold = X_np[train_index], X_np[val_index]
            y_train_fold, y_val_fold = y_np[train_index], y_np[val_index]
            
            # Prediksi menggunakan K-NN Native
            y_pred_fold = [k_nearest_neighbors(X_train_fold, y_train_fold, x_val, k) for x_val in X_val_fold]
            
            accuracy = accuracy_score(y_val_fold, y_pred_fold)
            total_accuracy.append(accuracy)
            
        avg_accuracy = np.mean(total_accuracy)
        
        if avg_accuracy > best_avg_accuracy:
            best_avg_accuracy = avg_accuracy
            best_k = k
            
    return best_k, best_avg_accuracy

# ----------------------------------------------------------------------------------
# #5. PELATIHAN DAN ANALISIS KINERJA
# ----------------------------------------------------------------------------------

def train_and_evaluate_model(df, k_manual=None, test_size=0.2, random_state=42):
    
    #Preprocessing Data (Memanggil tahap #3)
    X_df, y, scaler, feature_names = preprocess_data(df)
    
    #Penentuan K Final (Memanggil tahap #4)
    if len(X_df) > 5:
        k_optimal, accuracy_optimal = find_optimal_k(X_df, y)
        K_FINAL = k_optimal
    else: K_FINAL = 1; accuracy_optimal = 0.0

    #Pembagian Data Latih dan Uji (Untuk Evaluasi Internal)
    X_train_eval, X_test_eval, y_train_eval, y_test_eval = train_test_split(
        X_df, y, test_size=test_size, random_state=random_state
    )
    
    X_train_np = X_train_eval.values
    X_test_np = X_test_eval.values
    y_train_np = y_train_eval.values
    y_test_np = y_test_eval.values
    
    #Prediksi menggunakan K-NN Native
    y_pred = [k_nearest_neighbors(X_train_np, y_train_np, x_test, K_FINAL) for x_test in X_test_np]
    
    #Analisis Kinerja
    accuracy = accuracy_score(y_test_np, y_pred)
    precision = precision_score(y_test_np, y_pred, zero_division=0)
    recall = recall_score(y_test_np, y_pred, zero_division=0)
    f1 = f1_score(y_test_np, y_pred, zero_division=0)
    cm = confusion_matrix(y_test_np, y_pred)
    
    metrics = {
        'Accuracy': accuracy, 'Precision': precision, 'Recall': recall, 
        'F1-Score': f1, 'Confusion Matrix': cm.tolist(),
        'K_FINAL': K_FINAL, 
        'Optimal_K_Accuracy': accuracy_optimal 
    }
    
    #Mengembalikan model yang dilatih (seluruh data latih) dan metrik
    return metrics, (X_df.values, y.values), scaler, feature_names

# ----------------------------------------------------------------------------------
# #6. PREDIKSI AKHIR (APLIKASI SPK)
# ----------------------------------------------------------------------------------

def predict_batch_data_full(df_original, trained_model, scaler, feature_names, k):
    """Fungsi untuk memproses dan memprediksi seluruh data input yang di-upload."""
    
    df_features = df_original.copy()
    
    #Preprocessing (Pembersihan, Normalisasi IPK, dan Imputasi)
    def clean_and_convert_float_robust(series):
        series = series.astype(str).str.strip().str.replace(',', '.', regex=False)
        return pd.to_numeric(series, errors='coerce')
        
    for col in FEATURE_COLS_INDONESIA:
        if col in df_features.columns:
            df_features[col] = clean_and_convert_float_robust(df_features[col])
    
    for col in FEATURE_COLS_INDONESIA:
        if df_features[col].isnull().any():
            median_val = df_features[col].median()
            df_features[col].fillna(median_val, inplace=True)
            
    #Scaling (Menggunakan scaler yang sudah di-fit pada data training)
    X_scaled_np = scaler.transform(df_features[FEATURE_COLS_INDONESIA].values)
    
    #Prediksi K-NN Native
    X_train_np, y_train_np = trained_model
    predictions = [k_nearest_neighbors(X_train_np, y_train_np, x_scaled, k) for x_scaled in X_scaled_np]
    
    #Format Output
    df_original['Prediksi Risiko'] = ["RISIKO TINGGI (Putus Kuliah)" if p == 1 else "RISIKO RENDAH" for p in predictions]
    df_original['Nilai Prediksi'] = predictions
    
    return df_original
# Ice-Ice KNN Classifier

## Deskripsi Proyek
Proyek ini adalah aplikasi web berbasis **Streamlit** untuk mengklasifikasikan kondisi kesehatan rumput laut, khususnya untuk mendeteksi penyakit **Ice-Ice**. Sistem ini menggunakan metode **K-Nearest Neighbors (KNN)** untuk mengkategorikan gambar daun rumput laut menjadi dua kelas: **Sehat** dan **Sakit** (Ice-Ice).

Klasifikasi dilakukan dengan mengekstraksi fitur warna (Statistik RGB) dan fitur tekstur (GLCM) dari gambar yang diunggah, kemudian memprosesnya menggunakan model *machine learning* yang telah dilatih sebelumnya.

## Fitur Utama
- **Klasifikasi Gambar Real-time:** Unggah gambar dan dapatkan hasil prediksi secara instan.
- **Ekstraksi Fitur Otomatis:** Menghitung 18 fitur citra meliputi statistik warna dan tekstur GLCM.
- **Penyimpanan Hasil:** Hasil klasifikasi beserta nilai fitur disimpan otomatis ke file Excel (`ice-ice.xlsx`).
- **Riwayat & Unduhan:** Lihat riwayat klasifikasi dan unduh data hasil klasifikasi (Excel) serta kumpulan gambar (ZIP) melalui halaman utama.
- **Preprocessing Citra:** Gambar otomatis di-*resize* dan ditingkatkan kualitasnya menggunakan metode CLAHE sebelum diproses.

## Teknologi yang Digunakan
- **Bahasa Pemrograman:** Python
- **Framework Web:** Streamlit
- **Image Processing:** OpenCV, Scikit-Image, Pillow
- **Machine Learning:** Scikit-Learn (KNN, StandardScaler)
- **Data Manipulation:** Pandas, NumPy

## Instalasi

Ikuti langkah-langkah berikut untuk menjalankan proyek ini di lingkungan lokal Anda:

1. **Clone Repositori**
   ```bash
   git clone <url-repositori-anda>
   cd <nama-folder-proyek>
   ```

2. **Buat Virtual Environment (Opsional tapi disarankan)**
   ```bash
   python -m venv venv
   source venv/bin/activate  # Linux/Mac
   venv\Scripts\activate     # Windows
   ```

3. **Install Dependencies**
   Install semua library yang dibutuhkan dari file `requirements.txt`:
   ```bash
   pip install -r requirements.txt
   ```

## Cara Menjalankan Aplikasi

1. **Persiapan Model**
   Pastikan file model `ice-ice_model.sav` dan `scaler.sav` sudah ada di direktori utama. Jika belum, Anda bisa melatih model menggunakan data dari `dataset.csv` atau menjalankan skrip pelatihan (lihat bagian *Training Model*).

2. **Buat Struktur Folder**
   Pastikan ada folder berikut di direktori proyek Anda:
   - `image-dataset/` (untuk menyimpan gambar yang diunggah)
   - `result-Classification/` (untuk menyimpan file Excel hasil klasifikasi)

3. **Jalankan Streamlit**
   ```bash
   streamlit run stream-ice-ice.py
   ```

## Alur Kerja Sistem

### 1. Preprocessing & Ekstraksi Fitur
Sebelum diklasifikasi, gambar melalui tahap preprocessing berikut:
- **Resize:** Ukuran gambar diubah menjadi tinggi 400 piksel (menjaga aspek rasio).
- **Enhancement:** Kontras gambar ditingkatkan menggunakan metode **CLAHE** (Contrast Limited Adaptive Histogram Equalization) pada ruang warna LAB.

Fitur yang diekstrak (Total 18 Fitur):
- **Statistik Warna (RGB):** Mean, Standard Deviation, Skewness, dan Kurtosis pada masing-masing kanal warna.
- **Tekstur (GLCM):** Contrast, Correlation, Homogeneity, Energy, Entropy, dan Variance.

### 2. Klasifikasi
- Fitur yang telah diekstrak akan di-*scaling* menggunakan `StandardScaler`.
- Model KNN (dengan `k=5`) memprediksi kelas gambar (`sehat` atau `sakit`) beserta probabilitasnya.

### 3. Output
- Hasil prediksi ditampilkan di layar.
- Data detail disimpan ke `result-Classification/ice-ice.xlsx`.
- Gambar asli disalin ke folder `image-dataset/`.

## Training Model (Opsional)
Jika Anda perlu melatih ulang model atau menggunakan dataset baru, Anda dapat merujuk pada file `ambil data latih.py`. Skrip tersebut melakukan:
1. Membaca gambar dari direktori tertentu.
2. Ekstraksi fitur secara batch.
3. Membagi data menjadi data latih dan data uji (70:30).
4. Melatih model KNN dan menyimpan akurasinya.

*(Catatan: Untuk menghasilkan file `.sav` yang dibutuhkan aplikasi Streamlit, Anda perlu menambahkan kode `pickle.dump` pada skrip pelatihan untuk menyimpan objek `knn` dan `scaler`).*

## Struktur File
.
├── stream-ice-ice.py       # File utama aplikasi Streamlit
├── ambil data latih.py     # Skrip untuk ekstraksi fitur & training model
├── dataset.csv             # Dataset fitur yang telah diekstrak
├── requirements.txt        # Daftar library dependencies
├── ice-ice_model.sav       # File model KNN tersimpan
├── scaler.sav              # File scaler tersimpan
├── image-dataset/          # Folder penyimpanan gambar upload
└── result-Classification/  # Folder penyimpanan hasil Excel

---
*Dibuat untuk keperluan klasifikasi penyakit Ice-Ice pada rumput laut menggunakan Machine Learning.*
```

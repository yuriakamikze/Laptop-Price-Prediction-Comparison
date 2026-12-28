# Laptop-Price-Prediction-Comparison
Comparative analysis of Random Forest and Linear Regression models for laptop price prediction based on hardware specifications evaluated using R-squared, MAE, and RMSE.

# 💻 Laptop Price Prediction Comparison: Random Forest vs. Linear Regression

Proyek ini berisi studi komparasi algoritma **Random Forest** dan **Linear Regression** untuk memprediksi harga laptop berdasarkan spesifikasi perangkat keras (*hardware*), lengkap dengan *pipeline* pra-pemrosesan data, pemodelan di RapidMiner, serta aplikasi prediksi interaktif.

---

## 📌 Deskripsi Proyek
Penentuan harga laptop dipengaruhi oleh interaksi non-linear antar komponen seperti prosesor, kapasitas RAM, penyimpanan, dan kartu grafis (GPU). Penelitian ini membandingkan performa regresi linear (**Linear Regression**) dan metode *ensemble* berbasis pohon keputusan (**Random Forest**) menggunakan tiga metrik evaluasi utama:
* **R-Squared (R²)** – mengukur seberapa baik model menjelaskan variasi harga laptop.
* **MAE (*Mean Absolute Error*)** – mengukur rata-rata selisih absolut antara harga prediksi dan harga aktual.
* **RMSE (*Root Mean Squared Error*)** – mengukur akar rata-rata kuadrat kesalahan prediksi.

---

## 📂 Struktur Repository

```text
Laptop-Price-Prediction-Comparison/
├── Laptop price prediction app/   # Aplikasi web interaktif (Streamlit) untuk prediksi harga
├── dataset/                       # Dataset spesifikasi dan harga laptop
├── Grafik_Tabel_RMSE_MAE_R2.xlsx  # Rekapitulasi tabel & grafik hasil evaluasi model
├── laptop_price_comparison.rmp    # Desain proses pemodelan & pengujian di RapidMiner
├── preprocessing.py               # Skrip pembersihan dan pra-pemrosesan data (Python)
└── README.md                      # Dokumentasi proyek
```

---

## 🛠️ Teknologi & Tools yang Digunakan
* **RapidMiner Studio** – Perancangan alur pemodelan, *ablation study*, pelatihan, dan validasi silang (*cross-validation*).
* **Python** (`pandas`, `numpy`, `scikit-learn`, `streamlit`) – Pra-pemrosesan data dan implementasi aplikasi prediksi.
* **Microsoft Excel** – Visualisasi grafik dan tabel perbandingan metrik evaluasi ($R^2$, MAE, RMSE).

---

## 🚀 Cara Menjalankan Aplikasi Prediksi

1. **Clone repository ini:**
   ```bash
   git clone https://github.com
   cd "Laptop-Price-Prediction-Comparison/Laptop price prediction app"
   ```

2. **Instal pustaka yang dibutuhkan:**
   ```bash
   pip install -r requirements.txt
   ```
   *(Atau instal manual: `pip install streamlit pandas scikit-learn numpy`)*

3. **Jalankan aplikasi:**
   ```bash
   streamlit run app.py
   ```

---

## 📊 Ringkasan Hasil Evaluasi

| Algoritma | $R^2$ | MAE | RMSE |
| :--- | :---: | :---: | :---: |
| **Linear Regression** | `[Isi nilai R²]` | `[Isi nilai MAE]` | `[Isi nilai RMSE]` |
| **Random Forest** | `[Isi nilai R²]` | `[Isi nilai MAE]` | `[Isi nilai RMSE]` |

> *Detail lengkap perbandingan skenario fitur dan grafik evaluasi dapat dilihat pada file `Grafik_Tabel_RMSE_MAE_R2.xlsx`.*

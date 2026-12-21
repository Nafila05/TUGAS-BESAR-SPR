# Sistem Rekomendasi Resep Masakan (Model-Based CF: Co-Clustering)

Project Tugas Besar CLO 2 — Sistem Pemberi Rekomendasi.

## Ringkasan
- **Domain & Dataset**: Food.com Recipes and Interactions (`user_id`, `recipe_id`, `rating` 1–5 + metadata resep).
- **Metode**: **Co-Clustering** (Model-Based Collaborative Filtering — kategori *Clustering CF*, bukan Matrix Factorization), diimplementasikan menggunakan library `scikit-surprise`.
- **Evaluasi**: **5-Fold Cross Validation** dengan 4 metrik:
  1. **RMSE** (Root Mean Square Error)
  2. **MAE** (Mean Absolute Error)
  3. **Precision@5**
  4. **Recall@5**
- **User Interface**: Aplikasi web interaktif menggunakan **Streamlit** (`app.py`) untuk memasukkan `user_id` (*active user*) dan menampilkan Top-N rekomendasi resep.

## Cara Menjalankan di Lokal
```bash
# 1. Aktifkan virtual environment (Windows PowerShell)
.\.venv\Scripts\Activate.ps1

# 2. (Opsional) Download & bersihkan ulang dataset
python prepare_data.py

# 3. Jalankan evaluasi 5-Fold CV & latih model akhir
python evaluate.py

# 4. Jalankan UI Streamlit
streamlit run app.py
```

## Cara Menjalankan di Google Colab
Buka file `Recipe_Recommender_CoClustering_Colab.ipynb` di Google Colab, lalu klik **Runtime -> Run all**. Notebook sudah mencakup instalasi library, download dataset, preprocessing, 5-Fold Cross Validation, visualisasi grafik, dan simulasi input `user_id` interaktif (termasuk opsi UI sederhana dengan `ipywidgets`).

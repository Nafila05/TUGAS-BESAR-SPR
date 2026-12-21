# LAPORAN TUGAS KELOMPOK CLO 2
## Sistem Rekomendasi Resep Masakan Menggunakan Model-Based Collaborative Filtering (Co-Clustering)

---

### 1. Identitas Kelompok
- **Nama Kelompok**: Kelompok [Isi Nomor Kelompok]
- **Mata Kuliah**: Sistem Pemberi Rekomendasi
- **Anggota Kelompok**:
  1. [Nama Anggota 1] — [NIM]
  2. [Nama Anggota 2] — [NIM]
  3. [Nama Anggota 3] — [NIM]
  *(sesuaikan jumlah anggota)*

---

### 2. Penjelasan Aplikasi

#### 2.1 Latar Belakang & Tujuan
Banyaknya variasi resep masakan di platform kuliner digital membuat pengguna sering kesulitan memilih resep yang sesuai dengan selera mereka. Aplikasi **Sistem Rekomendasi Resep Masakan** ini dibangun untuk membantu *active user* menemukan rekomendasi resep masakan secara personal berdasarkan pola interaksi/rating pengguna lain yang memiliki preferensi serupa.

#### 2.2 Dataset
Dataset yang digunakan adalah **Food.com Recipes and Interactions** (`RAW_interactions.csv` dan `RAW_recipes.csv`).
- **Data mentah**: 1.132.367 interaksi rating.
- **Setelah pembersihan & *k-core filtering***:
  - Total interaksi valid (skala rating 1–5): **53.591 interaksi**
  - Jumlah *unique users*: **1.000 pengguna**
  - Jumlah *unique recipes*: **1.298 resep**
  - *Sparsity*: **95,87%**
  - Rata-rata rating: **4,73 / 5,00**
  - Distribusi rating: Bintang 1 (`135`), Bintang 2 (`434`), Bintang 3 (`1.866`), Bintang 4 (`8.630`), Bintang 5 (`42.526`).

#### 2.3 Metode yang Digunakan: Co-Clustering (Model-Based Collaborative Filtering)
Sesuai ketentuan tugas (**Model-based Collaborative Filtering selain Matrix Factorization**), sistem ini mengimplementasikan algoritma **Co-Clustering** (termasuk dalam kategori *Clustering CF* pada materi perkuliahan) menggunakan library Python `scikit-surprise`.

**Cara kerja Co-Clustering:**
- Pengguna ($u$) dan item/resep ($i$) dikelompokkan secara simultan ke dalam sejumlah cluster pengguna ($C_u$) dan cluster item ($C_i$), serta pasangan *co-cluster* ($C_{ui}$).
- Prediksi rating $\hat{r}_{ui}$ dihitung berdasarkan rata-rata *co-cluster* ditambah deviasi bias pengguna dan item terhadap rata-rata clusternya masing-masing:
  $$\hat{r}_{ui} = \overline{C_{ui}} + (\mu_u - \overline{C_u}) + (\mu_i - \overline{C_i})$$
  di mana $\overline{C_{ui}}$ adalah rata-rata rating pada *co-cluster* $(u, i)$, $\overline{C_u}$ rata-rata cluster pengguna, $\overline{C_i}$ rata-rata cluster item, $\mu_u$ rata-rata rating pengguna $u$, dan $\mu_i$ rata-rata rating resep $i$.

#### 2.4 Fitur User Interface (UI)
Antarmuka pengguna sederhana dibangun menggunakan **Streamlit** (`app.py`) — serta tersedia versi **Google Colab (`ipywidgets`)** — dengan fitur:
1. **Input Active User ID**: Pengguna dapat memilih `user_id` dari daftar *active user* maupun mengetikkan `user_id` secara manual (termasuk penanganan *cold-start user* dan validasi input).
2. **Pengaturan Top-N**: Slider untuk menentukan jumlah resep rekomendasi (5–20 resep).
3. **Output Daftar Rekomendasi**: Menampilkan Top-N resep yang belum pernah dirating user beserta nama resep, `recipe_id`, prediksi rating, estimasi waktu memasak, jumlah bahan, tags, dan daftar bahan utama.
4. **Riwayat Rating User & Tab Hasil Evaluasi**: Memudahkan verifikasi relevansi rekomendasi dan menampilkan ringkasan 5-Fold Cross Validation.

---

### 3. Penjelasan Tahapan Penting dalam Program

#### Tahap 1: Pengunduhan & Preprocessing Dataset (`prepare_data.py`)
1. Mengunduh dataset `RAW_interactions.csv` dan `RAW_recipes.csv`.
2. Menghapus interaksi dengan `rating == 0` (komentar tanpa bintang), nilai kosong (*null*), dan duplikat `(user_id, recipe_id)`.
3. Melakukan *iterative k-core filtering* (minimal 25 rating per user dan per resep, lalu diambil 1.000 user paling aktif) agar matriks interaksi lebih padat dan proses *Cross Validation* berjalan cepat.
4. Menggabungkan metadata resep (`name`, `minutes`, `n_ingredients`, `ingredients_preview`, `tags_preview`) dan menyimpannya ke `data/interactions_clean.csv` serta `data/recipes_clean.csv`.

> **[TEMPEL SCREENSHOT 1: Output terminal / Colab saat preprocessing data selesai]**

#### Tahap 2: Pemodelan Co-Clustering & Pengujian 5-Fold Cross Validation (`evaluate.py`)
1. Memuat data ke format `surprise.Dataset` dengan `Reader(rating_scale=(1, 5))`.
2. Membagi data menggunakan **5-Fold Cross Validation** (`KFold(n_splits=5, random_state=42, shuffle=True)`), sehingga setiap fold menguji 20% data tersembunyi (*test set*) berdasarkan model yang dilatih pada 80% data (*train set*).
3. Menguji 3 variasi konfigurasi jumlah cluster: `3×3`, `5×5`, dan `10×10`.
4. Menghitung **4 metrik pengujian** di setiap fold:
   - **RMSE** (*Root Mean Square Error*)
   - **MAE** (*Mean Absolute Error*)
   - **Precision@5** (threshold rating relevan $\ge 4.0$)
   - **Recall@5** (threshold rating relevan $\ge 4.0$)
5. Memilih konfigurasi terbaik (RMSE terendah), melatih model final pada seluruh dataset, dan menyimpannya ke `outputs/coclustering_model.pkl`.

> **[TEMPEL SCREENSHOT 2: Potongan kode / output terminal hasil 5-Fold Cross Validation]**

#### Tahap 3: Antarmuka Pengguna / User Interface (`app.py` / Colab)
1. Memuat model terlatih `coclustering_model.pkl` beserta data resep dan interaksi.
2. Saat pengguna memasukkan `user_id` (*active user*), sistem menyaring semua resep yang **belum pernah dirating** oleh user tersebut.
3. Model memprediksi rating untuk seluruh kandidat resep menggunakan `model.predict(uid, iid).est`, mengurutkannya dari tertinggi ke terendah, lalu menampilkan **Top-N resep rekomendasi**.

> **[TEMPEL SCREENSHOT 3: Tampilan UI Streamlit/Colab saat memasukkan Active User ID (misal `140132`) dan hasil Top-N resep yang direkomendasikan]**

> **[TEMPEL SCREENSHOT 4: Tampilan Tab Hasil Pengujian (5-Fold CV) pada UI]**

---

### 4. Analisa Berdasarkan Hasil Pengujian

#### 4.1 Perbandingan Konfigurasi Cluster (5-Fold Cross Validation)

| Konfigurasi (User × Item Clusters) | RMSE (Mean ± Std) | MAE (Mean ± Std) | Precision@5 (Mean ± Std) | Recall@5 (Mean ± Std) |
| :---: | :---: | :---: | :---: | :---: |
| **3 × 3 (Terbaik)** | **0.5548 ± 0.0055** | **0.3442 ± 0.0031** | **0.9597 ± 0.0028** | **0.5955 ± 0.0023** |
| 5 × 5 | 0.5710 ± 0.0070 | 0.3494 ± 0.0023 | 0.9602 ± 0.0019 | 0.5936 ± 0.0023 |
| 10 × 10 | 0.5935 ± 0.0052 | 0.3575 ± 0.0035 | 0.9604 ± 0.0016 | 0.5946 ± 0.0030 |

#### 4.2 Detail Hasil per Fold untuk Model Terbaik (`CoClustering 3×3`)

| Fold | RMSE | MAE | Precision@5 | Recall@5 |
| :---: | :---: | :---: | :---: | :---: |
| Fold 1 | 0.5520 | 0.3403 | 0.9607 | 0.5978 |
| Fold 2 | 0.5543 | 0.3462 | 0.9616 | 0.5925 |
| Fold 3 | 0.5636 | 0.3478 | 0.9592 | 0.5974 |
| Fold 4 | 0.5550 | 0.3447 | 0.9620 | 0.5941 |
| Fold 5 | 0.5488 | 0.3418 | 0.9551 | 0.5960 |
| **Rata-rata** | **0.5548** | **0.3442** | **0.9597** | **0.5955** |

> **[MASUKKAN GAMBAR: `outputs/evaluation_chart.png` — Grafik 5-Fold CV Error & Ranking Metrics]**

#### 4.3 Pembahasan & Analisa
1. **Akurasi Prediksi Rating (RMSE & MAE)**:
   - Model terbaik `CoClustering (3×3)` mencapai **RMSE = 0.5548** dan **MAE = 0.3442** pada skala rating 1–5. Artinya, rata-rata kesalahan absolut prediksi model hanya sekitar **0,34 bintang** dari rating asli pengguna.
   - Nilai standar deviasi yang sangat kecil di 5 fold (`±0.0055` untuk RMSE dan `±0.0031` untuk MAE) menunjukkan model sangat stabil dan tidak mengalami *overfitting*.
2. **Kualitas Ranking Rekomendasi (Precision@5 & Recall@5)**:
   - **Precision@5 sebesar 0.9597 (95,97%)** menunjukkan bahwa dari 5 resep teratas yang direkomendasikan sistem, hampir seluruhnya benar-benar disukai pengguna (rating aktual $\ge 4.0$). Tingginya nilai Precision ini juga dipengaruhi oleh karakteristik dataset Food.com yang didominasi rating positif (rata-rata rating 4,73).
   - **Recall@5 sebesar 0.5955 (59,55%)** menunjukkan sistem mampu menangkap hampir 60% dari total resep relevan yang ada di *test set* hanya dalam 5 rekomendasi teratas. Nilai ini wajar karena banyak *active user* memiliki lebih dari 5 resep relevan pada *test set*, sehingga batas maksimal Top-5 tidak dapat mencakup seluruhnya sekaligus.
3. **Pengaruh Jumlah Cluster (*Hyperparameter Analysis*)**:
   - Peningkatan jumlah cluster dari `3×3` menjadi `5×5` dan `10×10` justru meningkatkan nilai error (**RMSE naik dari 0.5548 ke 0.5935**, **MAE naik dari 0.3442 ke 0.3575**).
   - Hal ini disebabkan oleh fenomena *over-partitioning*: dengan sparsity 95,87%, membagi matriks ke terlalu banyak *co-cluster* membuat jumlah data di dalam tiap cluster menjadi terlalu sedikit sehingga estimasi rata-rata cluster kurang akurat. Oleh karena itu, konfigurasi **3×3** dipilih sebagai model final.

---

### 5. Link Source Code
- **Link Repository / Google Colab**: `[Tempel Link GitHub / Google Colab di sini]`
- **Status Akses**: Sudah diberikan akses (*Viewer/Editor*) ke **`yesy.diah@ittelkom-pwt.ac.id`**.

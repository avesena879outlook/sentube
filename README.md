# 📂 Struktur Proyek: SenTube

Dokumentasi mengenai arsitektur dan organisasi direktori untuk proyek **SenTube**.

## Menjalankan dashboard

```powershell
uv sync
uv run uvicorn app.main:app --reload
```

Buka `http://127.0.0.1:8000`. Dashboard menyediakan analisis satu komentar,
unggahan CSV, pengambilan komentar YouTube, serta perbandingan prediksi SVM
baseline dan SVM dengan seleksi fitur mRMR.

Model lokal yang dipakai saat ini adalah `artifacts/svm_baseline.joblib`
dan `artifacts/svm_mrmr.joblib` dari pencarian penuh mRMR k=100, 200, 300, 500.
Laporan metrik tersedia di `reports/training_report.json`. Keduanya masih
berstatus preliminary dan perlu dilatih ulang setelah adjudikasi label selesai.

Untuk mengukur efisiensi model terpilih secara terpisah dari waktu GridSearch:

```bash
uv run python scripts/benchmark_final_models.py --repeats 3
```

Hasilnya tersimpan di `reports/model_efficiency_benchmark.json` dan ditampilkan
di dashboard bersama Macro-F1, F1 per kelas, jumlah fitur, serta ukuran artefak.
Benchmark mengulang fit/predict pada split terkunci dalam proses Python baru;
durasi tidak mencakup pencarian parameter, pemuatan file, atau startup Python.

Editor CSV pada dashboard memakai Papa Parse 5.7.0. Paket dikunci di
`package-lock.json`, dan berkas browser-nya disimpan di `static/vendor` agar
dashboard tetap berjalan tanpa server npm. Setelah memilih CSV, periksa dan
ubah isinya di modal, pilih kolom komentar, lalu terapkan sebelum memproses batch.

---

## 🌳 Pohon Direktori (Directory Tree)

```text
sentube/
├── 📁 app/                          # Core Application Code
│   ├── 📄 __init__.py               # Python Package Initializer
│   ├── ⚙️ config.py                 # Settings, Konfigurasi & Path Artefak (.env)
│   ├── 🚀 main.py                   # FastAPI Entrypoint & Route Handlers
│   ├── 🤖 ml_pipeline.py            # Inference ML (Load Model & Predict)
│   ├── 🧹 preprocessor.py           # Text Preprocessing (Cleaning, Stemming, Stopwords)
│   └── 🛠️ services.py               # Services (YouTube Crawler & CSV Handling)
│
├── 📁 artifacts/                    # Model ML Output (Colab / Training Result)
│   ├── 📦 model_a_mrmr.joblib       # Model Utama (Feature Selection mRMR)
│   └── 📦 model_b_baseline.joblib   # Model Baseline
│
├── 📁 data/                         # Temporary File Storage
│   └── 📁 uploads/                  # Tempat Penyimpanan Sementara Upload/Crawl
│
├── 📁 notebooks/                    # Jupyter Notebooks (Eksperimen & Training)
│   ├── 📓 01_crawl_and_prep.ipynb   # Exploration & Data Preparation
│   └── 📓 02_training_svm_mrmr.ipynb # Training Model SVM + mRMR
│
├── 📁 templates/                    # Frontend HTML Templates (Jinja2)
│   ├── 📁 fragments/                # HTML Fragments (Alpine AJAX)
│   │   ├── 🧩 loading.html
│   │   └── 🧩 results.html
│   └── 📄 index.html                # Layout Utama (Alpine.js)
│
├── 📁 static/                       # Local Static Assets (CSS, JS, Images)
│
├── 📄 .env                          # Environment Variables (YouTube API Key)
├── 📄 .gitignore                    # Git Ignore Rules
└── 📄 create_dummy_models.py        # Script Generator Dummy Model untuk Local Run

# Deteksi Cyberbullying pada Komentar Instagram (Bahasa Indonesia)

Proyek ini membangun model klasifikasi teks untuk mendeteksi dan mengkategorikan komentar *cyberbullying* berbahasa Indonesia di Instagram ke dalam beberapa kelas sentimen/serangan, menggunakan pipeline preprocessing teks kustom (slang normalization, stopword removal dengan pengecualian kata negasi, stemming Sastrawi) dan model machine learning klasik (TF-IDF + Logistic Regression / Naive Bayes), dilengkapi eksplorasi topik dengan LDA.

## Daftar Isi
- [Latar Belakang](#latar-belakang)
- [Struktur Proyek](#struktur-proyek)
- [Label Klasifikasi](#label-klasifikasi)
- [Alur Kerja](#alur-kerja)
- [Instalasi](#instalasi)
- [Cara Menjalankan](#cara-menjalankan)
- [Hasil](#hasil)
- [Catatan & Keterbatasan](#catatan--keterbatasan)

## Latar Belakang
Komentar di media sosial Indonesia (Instagram, TikTok, dll) sering mengandung bahasa gaul, slang, dan ejaan tidak baku, yang membuat deteksi *cyberbullying* lebih sulit dibanding teks formal. Proyek ini mencoba menangani hal tersebut dengan:
- Normalisasi slang ke kata baku
- Mempertahankan kata-kata negasi (`tidak`, `bukan`, dll) yang biasanya dibuang sebagai stopword, agar makna kalimat tidak berubah
- Mempertahankan daftar kata kasar/penghinaan (`protected words`) agar tidak ikut ter-stem atau hilang saat preprocessing

## Struktur Proyek
```
.
├── notebooks/
│   └── cyberbullying_detection.ipynb   # notebook utama: scraping -> preprocessing -> training -> evaluasi
├── data/
│   ├── sudah_label_update.csv          # dataset komentar + label (raw, sudah dilabeli)
│   ├── Hasil_preprocessing_FIX.csv     # hasil setelah preprocessing
│   ├── slang_detected_from_401komen.csv # kamus slang yang terdeteksi otomatis dari dataset
│   └── indonesian-words.txt            # daftar kata baku bahasa Indonesia (referensi)
├── models/
│   ├── best_lr.pkl                     # model Logistic Regression terbaik (hasil GridSearchCV)
│   └── tfidf_vectorizer.pkl            # TF-IDF vectorizer yang sudah di-fit
├── docs/
│   └── (opsional: laporan/dokumentasi tambahan)
├── requirements.txt
├── .gitignore
└── README.md
```

> **Catatan:** sebelum push ke GitHub, pindahkan file dari folder unduhan kamu sesuai struktur di atas (lihat bagian [Instalasi](#instalasi)).

## Label Klasifikasi
Dataset menggunakan label berikut (sudah dinormalisasi dari berbagai variasi penulisan di kode):

| Label | Deskripsi |
|---|---|
| `Pujian` | Komentar positif/pujian |
| `Supportive` | Komentar mendukung |
| `Intelligence Attack` | Serangan terhadap kecerdasan (mis. "tolol", "goblok") |
| `Gender-Based Harassment` | Pelecehan berbasis gender |
| `Family Insult` | Penghinaan terhadap keluarga |
| `Body Shaming` | Penghinaan terhadap fisik |
| `Base Hate` | Ujaran kebencian umum |

## Alur Kerja
1. **Scraping data** — mengambil komentar dari YouTube/Instagram berdasarkan kata kunci dan kategori kata kunci tertentu (lihat cell scraping di notebook).
2. **Load & Normalisasi Label** — membaca `sudah_label_update.csv`, menyamakan variasi penulisan label (mis. `Body_Shaming` → `Body Shaming`).
3. **Preprocessing Teks**:
   - Lowercase, hapus URL/mention/hashtag/angka/simbol
   - Normalisasi slang (kamus otomatis + manual)
   - Stopword removal Bahasa Indonesia (kecuali kata negasi)
   - Stemming dengan Sastrawi (kecuali kata-kata `protected`)
4. **Ekstraksi Fitur** — TF-IDF dengan unigram + bigram (`ngram_range=(1,2)`, `max_features=3000`).
5. **Training Model**:
   - Logistic Regression dengan `GridSearchCV` (tuning `C`, `max_iter`)
   - Naive Bayes (`MultinomialNB`) sebagai pembanding
6. **Evaluasi** — akurasi, classification report, confusion matrix, dan analisis baris yang salah klasifikasi (misclassified).
7. **Prediksi Interaktif** — input komentar baru lalu diprediksi oleh kedua model.
8. **Eksplorasi Topik (opsional)** — LDA untuk melihat topik dominan dalam komentar.

## Instalasi

```bash
git clone https://github.com/<username>/<nama-repo>.git
cd <nama-repo>
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Download NLTK stopwords (sekali saja):
```python
import nltk
nltk.download('stopwords')
```

## Cara Menjalankan
1. Pastikan semua file data (`sudah_label_update.csv`, `slang_detected_from_401komen.csv`, `indonesian-words.txt`) ada di folder `data/`.
2. Buka notebook:
   ```bash
   jupyter notebook notebooks/cyberbullying_detection.ipynb
   ```
3. Jalankan cell secara berurutan dari atas ke bawah.
4. Model dan vectorizer hasil training akan otomatis tersimpan di folder kerja sebagai `best_lr.pkl` dan `tfidf_vectorizer.pkl` — pindahkan/arahkan ke folder `models/` jika perlu.

### Menggunakan model yang sudah dilatih
```python
import joblib

model = joblib.load('models/best_lr.pkl')
vectorizer = joblib.load('models/tfidf_vectorizer.pkl')

komentar = "kamu jelek banget sih"
komentar_proc = preprocess_text(komentar)  # fungsi preprocessing dari notebook
vec = vectorizer.transform([komentar_proc])
print(model.predict(vec))
```

## Hasil
Model terbaik adalah **Logistic Regression** hasil tuning `GridSearchCV` (parameter `C` dan `max_iter`), dibandingkan dengan **Multinomial Naive Bayes** sebagai baseline. Detail akurasi, classification report, dan confusion matrix dapat dilihat langsung pada output notebook (cell evaluasi).

## Catatan & Keterbatasan
- Penulisan label pada dataset mentah cukup bervariasi sehingga rawan kesalahan label di baris-baris tertentu; proses normalisasi label sudah dilakukan namun tidak menutup kemungkinan ada inkonsistensi residual.
- Daftar kata `protected` (kata kasar/sensitif) dan kamus slang masih bersifat manual/semi-otomatis, sehingga cakupannya terbatas pada pola bahasa yang muncul di dataset ini.
- API key untuk scraping pada notebook adalah contoh dan **wajib diganti/dihapus** sebelum publikasi ke GitHub (lihat bagian Keamanan).

## ⚠️ Keamanan — Sebelum Push ke GitHub
Notebook ini mengandung **API key YouTube** yang ter-hardcode di cell scraping. **Hapus atau ganti dengan environment variable** sebelum melakukan commit, contoh:
```python
import os
API_KEY = os.environ.get("YOUTUBE_API_KEY")
```
Jangan lupa juga revoke/regenerate API key yang lama jika sudah pernah ter-commit.

## Lisensi
Proyek ini dibuat untuk keperluan tugas/akademik. Silakan gunakan dan modifikasi sesuai kebutuhan.

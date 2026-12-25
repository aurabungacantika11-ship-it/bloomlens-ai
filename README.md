# BloomLens

Memeriksa level taksonomi Bloom (L2–L6) pada capaian pembelajaran mata kuliah, dalam bahasa Indonesia, Inggris, atau campuran.

**Aplikasi:** https://bloomlens-ai.streamlit.app

**Tautan:** Kode: https://github.com/aurabungacantika11-ship-it/bloomlens-ai · Demo web (berjalan di browser): https://aurabungacantika11-ship-it.github.io/bloomlens-web/

Untuk dosen dan penyusun kurikulum. Alat bantu, bukan pengganti penilaian ahli kurikulum.

## Masalah
Kalimat capaian menentukan apa yang diajarkan dan diujikan. Memeriksa levelnya satu per satu lambat, dan kata kerja yang sama bisa berarti level berbeda. Pada korpus yang dipakai, **85% capaian (774 dari 910) berada di L2–L3**; hanya 136 di L4–L6. Ini berlaku untuk korpus ini, bukan semua kampus. Alat seperti ini membantu dosen melihat apakah capaian mata kuliahnya condong ke tingkat berpikir rendah.

## Cara kerja
1. TF-IDF kata (1–2 gram) membaca kata dan konteks.
2. Fitur tambahan menandai **kata kerja tertinggi** dalam kalimat (`bl.py`).
3. Logistic Regression dengan bobot kelas memberi peluang tiap level.
4. Hasil ditandai **perlu dicek** bila selisih dua peluang teratas di bawah 0,736, atau kata kerjanya tidak dikenal atau tidak ditemukan.

Model linear dipilih karena datanya kecil (910 kalimat) dan alasan tiap tebakan bisa ditampilkan. Model bahasa (transformer) belum dicoba, jadi belum diketahui apakah hasilnya lebih baik.

## Data
Korpus IndoBloom-AI (lisensi CC BY 4.0). Sitasi:

> Handayani, T. P., Idris, N., & Shuib, L. (2026). *IndoBloom-AI: An Indonesian AI Curriculum Corpus with Bloom's Taxonomy Annotations* [Dataset]. Zenodo. https://doi.org/10.5281/zenodo.20372936

File yang kami pakai berisi 953 baris dengan 19 kode institusi.

953 baris; kalimat kembar dengan label bertentangan dibuang, kembar murni disisakan satu. Hasilnya 910 kalimat dari 19 institusi: L2 319, L3 455, L4 35, L5 25, L6 76. Korpus tidak disertakan di repo ini.

## Hasil (macro-F1, makin dekat 1 makin baik)
| Model | Validasi silang 5×5 | Institusi yang belum dilihat |
|---|---|---|
| Baseline TF-IDF + LR | 0,659 ± 0,014 | 0,580 |
| + bobot kelas | 0,720 ± 0,006 | 0,686 |
| Kata kerja utama saja | 0,719 ± 0,002 | **0,726** |
| Model aplikasi | **0,743 ± 0,010** | 0,714 |

Pada institusi baru, model kata kerja saja sedikit lebih baik daripada model aplikasi. Keunggulan model aplikasi pada validasi silang belum terbukti bertahan di kampus lain.

Angka 0,726 pada model kata kerja saja dihitung dari eksperimen kami sendiri (`train.py`), bukan benchmark penulis dataset dan tidak disalin dari publikasi mana pun.

| Level | Precision | Recall | F1 | Jumlah |
|---|---|---|---|---|
| L2 Memahami | 0,89 | 0,85 | 0,87 | 319 |
| L3 Menerapkan | 0,87 | 0,85 | 0,86 | 455 |
| L4 Menganalisis | 0,53 | 0,51 | 0,52 | 35 |
| L5 Mengevaluasi | 0,69 | 0,81 | 0,75 | 25 |
| L6 Mencipta | 0,65 | 0,81 | 0,72 | 76 |

Tebakan tanpa tanda ragu (menurut selisih peluang) benar 90,9%; yang ragu benar 64,2%. Tanda untuk kata kerja tidak dikenal belum dievaluasi terpisah.

## Analisis kesalahan
L4 paling sulit: dari 35 kalimat, rata-rata hanya 17,8 yang benar, dan 9,2 terbaca sebagai L3. Contoh L4 terlalu sedikit untuk memisahkan "menganalisis" dari "menerapkan teknik analisis"; penyebab ini dugaan, belum diuji.

## Pemeriksaan kebocoran lewat metadata
186 dari 910 kalimat memuat awalan kode (mis. `CPMK 12:`) atau nomor mata kuliah panjang. Setelah dibuang di dalam pipeline, macro-F1 model aplikasi 0,737 ± 0,010 (asli 0,743 ± 0,010), jadi tidak ada tanda kebocoran besar. Kodenya ada di notebook (`BloomLens_AI_v2_2.ipynb`).

## Keterbatasan
- Label berasal dari pembuat dataset dan belum diperiksa ulang ahli kurikulum.
- L4 dan L5 hanya puluhan contoh, jadi angkanya goyah.
- Tidak ada L1, dan model tidak dilatih pada soal ujian.
- Contoh kalimat perbaikan dinilai oleh model yang sama.

## Menjalankan
```bash
pip install -r requirements.txt
```
```bash
streamlit run streamlit_app.py
```

## Mengulang latihan dan evaluasi
```bash
python train.py path/ke/indobloom_ai_corpus.csv
```
Hasil ada di folder `hasil/`. Dengan korpus ber-md5 `8e13dc3e5bdfac01d1c4e5f06806ff14` dan scikit-learn 1.6.1, skrip ini menghasilkan model yang sama dengan `bloomlens_model.joblib` (selisih peluang di bawah 0,000001).

## Tes
```bash
pip install pytest
```
```bash
python -m pytest -q
```

## Isi repo
| File | Isi |
|---|---|
| `streamlit_app.py` | Antarmuka |
| `bl.py` | Pembacaan kata kerja dan contoh perbaikan |
| `train.py` | Latih ulang dan evaluasi |
| `tests/` | Tes pembacaan, model, dan aplikasi |
| `bloomlens_model.joblib` | Model yang dipakai aplikasi |

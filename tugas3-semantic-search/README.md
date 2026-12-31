# Semantic Search Artikel HRD dan Karier

Tugas 3 Temu Kembali Informasi, Kelompok 6, Kelas B.

- Nafhilal Akbiratul Firmansyah (202210370311099)
- Halid Ahmad Baladraf (202210370311353)

Sistem pencarian pada 130 artikel blog Seputar Kerja KitaLulus dengan TF-IDF, BM25, Semantic Search (`intfloat/multilingual-e5-base`), dan Hybrid Search (RRF).

## Struktur

| Lokasi | Isi |
| --- | --- |
| `app.py` | Prototipe Streamlit |
| `src/` | Prapemrosesan, indeks, metode pencarian, metrik |
| `notebooks/` | Embedding, perbandingan, dan evaluasi |
| `data/` | Dataset dan inverted index |
| `evaluation/` | Query, ground truth, dan hasil |

## Menjalankan

```bash
pip install -r requirements.txt
streamlit run app.py
```

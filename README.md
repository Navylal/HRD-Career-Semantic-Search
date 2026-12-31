# 🔎 HRD & Career Article Search
### Semantic Search and Hybrid Search compared with TF-IDF and BM25

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![SentenceTransformers](https://img.shields.io/badge/Sentence--Transformers-multilingual--e5-orange)
![BM25](https://img.shields.io/badge/BM25-baseline-green)
![Streamlit](https://img.shields.io/badge/Streamlit-app-red?logo=streamlit&logoColor=white)

<div align="center">
  <img src="https://img.shields.io/badge/Documents-130-purple" alt="Documents">
  <img src="https://img.shields.io/badge/Chunks-1181-purple" alt="Chunks">
  <img src="https://img.shields.io/badge/Queries-14-blue" alt="Queries">
  <img src="https://img.shields.io/badge/Methods-4-blue" alt="Methods">
</div>

---

## 📋 Table of Contents
- [Project Description](#-project-description)
- [Installation Steps](#-installation-steps)
- [Method Description](#-method-description)
- [Results and Analysis](#-results-and-analysis)
- [Live Demo Link](#-live-demo-link)
- [Project Structure](#-project-structure)
- [Technologies Used](#-technologies-used)

---

## 🎯 Project Description

This project searches Indonesian HR and career articles. Embedding-based Semantic Search is compared with TF-IDF and BM25, and BM25 is combined with Semantic Search using Reciprocal Rank Fusion (RRF). It was built for Assignment 3 of Information Retrieval (Temu Kembali Informasi), Informatics, UMM.

### 📦 Dataset

**Source:** the "Seputar Kerja" blog by [KitaLulus](https://www.kitalulus.com/blog/seputar-kerja), crawled in Assignment 1.

| Item | Value |
|---|---|
| Documents | 130 |
| Columns used | `doc_id`, `title`, `url`, `content_clean` |
| Vocabulary (inverted index) | 5,754 terms |
| Postings | 35,350 |
| Chunks for embedding | 1,181 |

Cleaning steps:
- Repaired broken characters (mojibake)
- Removed repeated site template paragraphs and promotional lines
- Applied case folding, stopword removal and Sastrawi stemming for TF-IDF and BM25

---

## 🚀 Installation Steps

```bash
git clone https://github.com/Navylal/HRD-Career-Semantic-Search.git
cd HRD-Career-Semantic-Search

python -m venv .venv
.venv\Scripts\activate          # Windows

pip install -r requirements.txt
streamlit run app.py
```

The first run downloads the embedding model and encodes all chunks. To reproduce the evaluation, run `notebooks/Tugas3_Semantic_Search.ipynb`.

---

## 🏗️ Method Description

### 🔄 Pipeline

```
130 articles
    ↓  cleaning
    ├── preprocessing → inverted index → TF-IDF | BM25
    └── chunking (180 words) → E5 embeddings → cosine similarity
                                                    ↓
                               BM25 + Semantic → RRF (k = 60)
                                                    ↓
                                          Streamlit app
```

### 📚 Methods Compared

| Method | Description |
|---|---|
| TF-IDF | Vector Space Model with cosine similarity |
| BM25 | k1 = 1.2, b = 0.75 |
| Semantic Search | `intfloat/multilingual-e5-base`, document score = best chunk score |
| Hybrid Search | RRF of the BM25 and Semantic rankings |

---

## 📊 Results and Analysis

| Method | P@5 | R@5 | MAP@10 | MRR |
|---|---|---|---|---|
| TF-IDF | 0.500 | 0.730 | 0.774 | 0.929 |
| BM25 | 0.557 | 0.771 | 0.873 | 1.000 |
| Semantic Search | 0.600 | 0.788 | 0.902 | 1.000 |
| Hybrid (RRF) | 0.600 | 0.790 | 0.914 | 1.000 |

![Evaluation results](evaluation/hasil_evaluasi.png)

### 🚧 Limitations

- One source website and 130 documents.
- Only 14 queries, with manual binary relevance judgments.
- The system measures closeness between vectors and does not understand meaning as a human does.

---

## 🌐 Live Demo Link

_Coming soon_

### 🎨 App Features
- Semantic Search, Hybrid Search and BM25
- Adjustable Top-k
- Score and the most relevant passage for each result

---

## 📁 Project Structure

```
tugas3-semantic-search/
├── data/                      # dataset and inverted index
├── evaluation/                # queries, ground truth, results
├── notebooks/
│   └── Tugas3_Semantic_Search.ipynb
├── src/                       # preprocessing, retrieval, metrics
├── app.py                     # Streamlit app
├── requirements.txt
└── README.md
```

---

## 🛠️ Technologies Used

![Sentence-Transformers](https://img.shields.io/badge/Sentence--Transformers-orange)
![PySastrawi](https://img.shields.io/badge/PySastrawi-green)
![Pandas](https://img.shields.io/badge/Pandas-darkblue?logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-blue?logo=numpy&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-red?logo=streamlit&logoColor=white)

---

<div align="center">

**Information Retrieval Assignment 3 · Informatics, University of Muhammadiyah Malang**

Nafhilal Akbiratul Firmansyah (202210370311099) · Halid Ahmad Baladraf (202210370311353)

GitHub: [@Navylal](https://github.com/Navylal)

</div>
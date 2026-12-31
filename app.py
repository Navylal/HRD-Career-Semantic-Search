from html import escape
from pathlib import Path

import pandas as pd
import streamlit as st

from src.semantic import MODEL_NAME, SemanticEngine

ROOT = Path(__file__).parent
METHODS = {
    "Semantic Search": "Mencari artikel berdasarkan kemiripan makna, meski kata yang dipakai berbeda.",
    "Hybrid (RRF)": "Menggabungkan peringkat BM25 dan Semantic Search dengan Reciprocal Rank Fusion.",
    "BM25": "Mencocokkan kata kunci, dengan memperhitungkan kelangkaan kata dan panjang artikel.",
}

st.set_page_config(page_title="Semantic Search HRD & Karier", page_icon="🔎", layout="wide")
st.markdown("""<style>
.block-container {max-width: 1250px; padding-top: 3.5rem;}
[data-testid="stSidebar"] {background: #FFF; border-right: 1px solid #E2E8F0;}
[data-testid="stVerticalBlockBorderWrapper"] {background: #FFF;}
.stat {background:#FFF; border:1px solid #E2E8F0; border-radius:8px; padding:10px 16px; margin-bottom:8px;}
.stat span {color:#475569; font-size:.85rem; display:block;}
.stat b {font-size:1.15rem;}
.card {background:#FFF; border:1px solid #E2E8F0; border-radius:8px; padding:16px; margin-bottom:12px;}
.card a {color:#0F766E; font-weight:600; font-size:1.05rem; text-decoration:none;}
.card a:hover {text-decoration:underline;}
.meta {color:#64748B; font-size:.82rem; margin:4px 0;}
.snippet {color:#475569; font-size:.92rem; display:-webkit-box; -webkit-line-clamp:2;
          -webkit-box-orient:vertical; overflow:hidden;}
.bar {background:#F1F5F9; border-radius:4px; height:6px; margin:8px 0 2px;}
.bar div {height:6px; border-radius:4px;}
</style>""", unsafe_allow_html=True)


def html(text):
    st.markdown(text, unsafe_allow_html=True)


def bar(percent, color="#0F766E"):
    return f'<div class="bar"><div style="width:{percent:.1f}%;background:{color}"></div></div>'


def stats(items):
    for col, (label, value) in zip(st.columns(len(items)), items):
        with col:
            html(f'<div class="stat"><span>{label}</span><b>{value}</b></div>')


def number(n):
    return f"{n:,}".replace(",", ".")


@st.cache_resource(show_spinner="Memuat model dan embedding...")
def get_engine():
    return SemanticEngine()


@st.cache_data
def load_evaluation():
    return pd.read_csv(ROOT / "evaluation" / "hasil_ringkasan.csv").set_index("metode")


def set_query(text):
    st.session_state.query = text


engine = get_engine()
evaluation = load_evaluation()
# pertahankan query saat pindah halaman
st.session_state.query = st.session_state.get("query", "")

with st.sidebar:
    st.markdown("### Semantic Search\nHRD & Karier")
    page = st.radio("Navigasi", ["Pencarian", "Evaluasi", "Tentang Dataset"])
    st.divider()
    method = st.radio("Metode pencarian", list(METHODS))
    k = st.slider("Top-k", 5, 20, 5, help="Jumlah maksimum hasil.")
    st.divider()
    st.caption("Dataset: blog Seputar Kerja, KitaLulus")


def search_page():
    st.subheader("Pencarian Artikel")
    stats([("Artikel", number(len(engine.docs))), ("Chunk", number(len(engine.chunks))),
           ("Term", number(len(engine.index.terms))), ("Model", MODEL_NAME.split("/")[-1])])
    field, button = st.columns([8, 1])
    field.text_input("Query", key="query", label_visibility="collapsed",
                     placeholder="mis. cara menjawab soal gaji saat wawancara")
    button.button("Cari", type="primary")
    examples = ["cara membuat CV", "contoh surat lamaran kerja"]
    for col, example in zip(st.columns([2, 2, 5]), examples):
        col.button(example, on_click=set_query, args=(example,))
    st.divider()

    main, side = st.columns([3, 1])
    with side:
        with st.container(border=True):
            st.markdown(f"**Tentang {method}**")
            st.write(METHODS[method])
        with st.container(border=True):
            st.markdown("**Perbandingan MAP@10**")
            best = evaluation["MAP@10"].idxmax()
            for name, value in evaluation["MAP@10"].items():
                color = "#0F766E" if name == best else "#94A3B8"
                html(f"{name}: <b>{value:.3f}</b>{bar(value * 100, color)}")
    with main:
        show_results(st.session_state.query.strip())


def show_results(query):
    if not query:
        st.info("Ketik query atau pilih salah satu contoh di atas.")
        return
    semantic = engine.semantic(query)
    passages = {d: c for d, _, c in semantic}
    if method == "Semantic Search":
        results = [(d, s) for d, s, _ in semantic[:k]]
    elif method == "Hybrid (RRF)":
        results = engine.hybrid(query, k)
    else:
        results = engine.classic_ranking(query)[:k]
    if not results:
        st.warning("Tidak ada artikel yang cocok. Coba kata kunci lain atau pilih Semantic Search.")
        return
    st.markdown(f"**{len(results)} hasil** dengan {method}")
    top = results[0][1]
    for rank, (doc_id, score) in enumerate(results, start=1):
        row = engine.docs.loc[doc_id]
        relative = max(score / top, 0) * 100 if top > 0 else 0
        html(f'<div class="card"><a href="{escape(row["url"])}" target="_blank">'
             f'{rank}. {escape(row["title"])}</a>'
             f'<div class="meta">{doc_id}, skor {score:.4f}</div>{bar(relative)}'
             f'<div class="snippet">{escape(passages[doc_id][:600])}</div></div>')


def evaluation_page():
    st.subheader("Evaluasi")
    best = evaluation["MAP@10"].idxmax()
    st.write(f"Metode dengan MAP@10 tertinggi: **{best}**")
    stats([(metric, f"{value:.3f}") for metric, value in evaluation.loc[best].items()])
    st.bar_chart(evaluation.T, stack=False,
                 color=["#CBD5E1", "#94A3B8", "#5EEAD4", "#0F766E"][:len(evaluation)])
    st.dataframe(evaluation.style.format("{:.3f}"))
    st.caption("Diuji dengan 14 query, penilaian relevansi manual.")


def dataset_page():
    st.subheader("Tentang Dataset")
    postings = sum(e["df"] for e in engine.index.terms.values())
    stats([("Dokumen", number(len(engine.docs))), ("Term", number(len(engine.index.terms))),
           ("Posting", number(postings)), ("Chunk", number(len(engine.chunks)))])
    st.write("Sumber: blog [Seputar Kerja KitaLulus](https://www.kitalulus.com/blog/seputar-kerja).")
    st.markdown("#### Alur sistem")
    st.graphviz_chart("""digraph { rankdir=LR; node [shape=box, style=rounded, color="#0F766E"];
        "Artikel" -> "Cleaning";
        "Cleaning" -> "Inverted index" -> "TF-IDF / BM25";
        "Cleaning" -> "Chunking" -> "Embedding E5" -> "Semantic Search";
        "TF-IDF / BM25" -> "RRF" [label="BM25"]; "Semantic Search" -> "RRF";
        "RRF" -> "Aplikasi"; }""")


{"Pencarian": search_page, "Evaluasi": evaluation_page, "Tentang Dataset": dataset_page}[page]()

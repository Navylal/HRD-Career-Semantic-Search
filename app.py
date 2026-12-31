import streamlit as st

from src.semantic import MODEL_NAME, SemanticEngine

st.set_page_config(page_title="Semantic Search HRD & Karier", page_icon="🔎", layout="wide")


@st.cache_resource(show_spinner="Memuat model dan embedding...")
def get_engine():
    return SemanticEngine()


engine = get_engine()
st.title("🔎 Semantic Search HRD & Karier")
st.caption(f"{len(engine.docs)} artikel · {len(engine.chunks)} chunk · model {MODEL_NAME}")
mode = st.sidebar.radio("Metode", ["Semantic Search", "Hybrid (RRF)", "BM25"])
k = st.sidebar.slider("Top-k", 5, 20, 5)
query = st.text_input("Masukkan query", placeholder="mis. cara menjawab soal gaji saat wawancara")

if query.strip():
    semantic = engine.semantic(query)
    best = {d: c for d, _, c in semantic}
    if mode == "Semantic Search":
        results = [(d, s) for d, s, _ in semantic[:k]]
    elif mode == "Hybrid (RRF)":
        results = engine.hybrid(query, k)
    else:
        results = engine.classic_ranking(query)[:k]
    if not results:
        st.warning("Tidak ada dokumen yang cocok.")
    for rank, (doc_id, score) in enumerate(results, start=1):
        row = engine.docs.loc[doc_id]
        st.markdown(f"**{rank}. [{row['title']}]({row['url']})**")
        st.caption(f"{doc_id} · skor {score:.4f}")
        st.write(best[doc_id][:600] + ("..." if len(best[doc_id]) > 600 else ""))
        st.divider()

import re
import unicodedata
from functools import lru_cache

import pandas as pd
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory

URL_RE = re.compile(r"https?://\S+|www\.\S+")
EMAIL_RE = re.compile(r"\S+@\S+\.\S+")
TOKEN_RE = re.compile(r"[a-z]+")

PHRASE_NORMALIZATION = {
    "e-mail": "email",
    "e mail": "email",
    "résumé": "resume",
    "curriculum vitae": "cv",
}
TOKEN_NORMALIZATION = {
    "karir": "karier",
    "resumes": "resume",
    "skills": "skill",
    "templates": "template",
    "interviews": "interview",
}

DOMAIN_KEEP = {
    "kerja", "bekerja", "dikerjakan", "mengerjakan",
    "pertanyaan", "pertanyakan", "tanya", "bertanya", "menanyakan", "ditanyakan",
    "jawab", "jawaban", "menjawab", "dijawab",
    "ibu", "masuk", "tes", "mata", "hari", "bulan",
}
EXTRA_STOPWORDS = {"kitalulus", "dll", "dsb", "dst", "yg", "dg", "dgn", "nggak", "gak", "ga"}

STOPWORDS = (set(StopWordRemoverFactory().get_stop_words()) - DOMAIN_KEEP) | EXTRA_STOPWORDS

_STEMMER = StemmerFactory().create_stemmer()
STEM_EXCEPTIONS = {
    "pengalaman": "pengalaman",
    "menarik": "menarik",
    "perusahaan": "perusahaan",
}


@lru_cache(maxsize=None)
def stem_word(word: str) -> str:
    if word in STEM_EXCEPTIONS:
        return STEM_EXCEPTIONS[word]
    return _STEMMER.stem(word)


ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200d\ufeff]")
MOJIBAKE_RE = re.compile(r"[\u00c2-\u00f4][\u0080-\u00bf]{1,3}")


def fix_mojibake(text: str) -> str:
    if not isinstance(text, str):
        return text

    def _fix(m):
        try:
            return m.group(0).encode("latin-1").decode("utf-8")
        except (UnicodeEncodeError, UnicodeDecodeError):
            return m.group(0)
    text = MOJIBAKE_RE.sub(_fix, text)
    text = re.sub("\u00c2(?=\\s|$)", "", text)
    text = MOJIBAKE_RE.sub("", text)
    return ZERO_WIDTH_RE.sub("", text)


def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = unicodedata.normalize("NFKC", text)
    text = URL_RE.sub(" ", text)
    text = EMAIL_RE.sub(" ", text)
    text = text.lower()
    for src, dst in PHRASE_NORMALIZATION.items():
        text = text.replace(src, dst)
    return text


def tokenize(text: str) -> list:
    return [t for t in TOKEN_RE.findall(text) if len(t) > 1]


def normalize_tokens(tokens: list) -> list:
    return [TOKEN_NORMALIZATION.get(t, t) for t in tokens]


def remove_stopwords(tokens: list) -> list:
    return [t for t in tokens if t not in STOPWORDS]


def stem_tokens(tokens: list) -> list:
    return [stem_word(t) for t in tokens]


def preprocess(text: str) -> list:
    tokens = tokenize(clean_text(text))
    tokens = normalize_tokens(tokens)
    tokens = remove_stopwords(tokens)
    tokens = stem_tokens(tokens)
    tokens = remove_stopwords(tokens)
    return [t for t in tokens if len(t) > 1]


def preprocess_verbose(text: str) -> dict:
    s1 = clean_text(text)
    s2 = normalize_tokens(tokenize(s1))
    s3 = remove_stopwords(s2)
    s4 = stem_tokens(s3)
    s5 = remove_stopwords(s4)
    return {"case_folding": s1, "tokenisasi": s2, "stopword_removal": s3,
            "stemming": s4, "hasil_akhir": s5}


def load_clean_dataset(path: str) -> tuple:
    df = pd.read_csv(path)
    report = {"awal": len(df)}
    for col in ["doc_id", "title", "url", "content"]:
        df[col] = df[col].astype("string").str.strip()
    n_rusak = int(df["content"].str.contains("[\u00c2\u00c3\u00e2]", regex=True, na=False).sum())
    df["title"] = df["title"].map(fix_mojibake)
    df["content"] = df["content"].map(fix_mojibake)
    report["dokumen_mojibake_diperbaiki"] = n_rusak
    df = df.dropna(subset=["doc_id", "title", "content"])
    df = df[df["content"].str.len() > 0]
    report["setelah_buang_kosong"] = len(df)
    df = df.drop_duplicates(subset="url").drop_duplicates(subset="content")
    report["setelah_buang_duplikat"] = len(df)
    return df.reset_index(drop=True), report


LOKER_RE = re.compile(r"^\s*loker\s*:", re.I)
BACA_RE = re.compile(r"^\s*(baca juga|baca lainnya|baca selengkapnya|lihat juga|simak juga)\b", re.I)


def remove_boilerplate(df: pd.DataFrame, min_doc_freq: int = 10) -> tuple:
    from collections import Counter
    split = lambda t: [p.strip() for p in str(t).split("\n") if p.strip()]
    doc_freq = Counter(p for t in df["content"] for p in set(split(t)))
    boiler = {p for p, n in doc_freq.items() if n >= min_doc_freq}
    titles = set(df["title"])
    removed = Counter()
    cleaned = []
    for title, content in zip(df["title"], df["content"]):
        keep = []
        for p in split(content):
            if p in boiler:
                removed["sering berulang"] += 1
            elif p in titles and p != title:
                removed["judul artikel lain"] += 1
            elif LOKER_RE.match(p):
                removed["promosi Loker"] += 1
            elif BACA_RE.match(p):
                removed["tautan Baca Juga"] += 1
            else:
                keep.append(p)
        cleaned.append("\n".join(keep))
    df = df.copy()
    df["content_clean"] = cleaned
    return df, {"paragraf_dibuang": dict(removed), "jenis_paragraf_berulang": len(boiler)}


def build_preprocessed_dataset(src_csv: str, dst_csv: str) -> pd.DataFrame:
    df, report = load_clean_dataset(src_csv)
    df, bp_report = remove_boilerplate(df)
    df["text_index"] = df["title"] + ". " + df["content_clean"]
    df["tokens"] = df["text_index"].map(preprocess)
    df["n_tokens"] = df["tokens"].map(len)
    out = df[["doc_id", "title", "url", "crawl_date", "content_clean", "n_tokens"]].copy()
    out["tokens_preprocessed"] = df["tokens"].map(" ".join)
    out.to_csv(dst_csv, index=False, encoding="utf-8")
    print("Laporan pembersihan:", report, bp_report)
    return df


if __name__ == "__main__":
    contoh = "Cara Membuat CV Profesional yang Menarik Agar Dilirik HRD! Lihat https://kitalulus.com"
    for k, v in preprocess_verbose(contoh).items():
        print(f"{k:17}: {v}")

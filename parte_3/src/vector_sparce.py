import re
import pickle
import pandas as pd
import nltk
from nltk.corpus import stopwords
from rank_bm25 import BM25Okapi

from config import PATH_CHUNKS, PATH_SPARSE_INDEX

nltk.download("stopwords", quiet=True)
STOPWORDS_ES = set(stopwords.words("spanish"))


'''
3.1 Vectores sparse
'''


def clean_hyphenation(text):
    # podemos notar en el texto que algunas palabras están separadas por un guión y un espacio,
    # Esta función busca y elimina esos guiones y espacios para unir las palabras correctamente.

    text = str(text)
    text = re.sub(r"(\w)-\s+(\w)", r"\1\2", text)  # Im- puestos -> Impuestos
    return text


def tokenize(text: str):
    # separa el texto en tokens, eliminando puntuación y convirtiendo a minúsculas.
    # también elimina stopwords
    text = clean_hyphenation(text)
    text = text.lower()
    text = re.sub(r"[^a-záéíóúñü0-9\s]", " ", text)
    tokens = text.split()
    tokens = [t for t in tokens if t not in STOPWORDS_ES]

    return tokens


def build_corpus():
    # carga el csv de chunks (ruta fija desde config) y devuelve doc_ids, corpus_tokens

    df_chunks = pd.read_csv(PATH_CHUNKS)
    doc_ids = df_chunks["id_chunk"].tolist()
    corpus_tokens = [tokenize(t) for t in df_chunks["chunk"].tolist()]
    return doc_ids, corpus_tokens


def build_index(corpus_tokens):
    # construye el índice bm25 a partir del corpus tokenizado
    return BM25Okapi(corpus_tokens)


'''
3.2 Almacenamiento.
guarda y carga el índice bm25 y los doc_ids en disco usando pickle. doc_ids
es la referencia al id original de los chunks.
'''


def save_index(bm25, doc_ids):
    # guarda el índice bm25 junto a doc_ids en disco usando pickle
    with open(PATH_SPARSE_INDEX, "wb") as f:
        pickle.dump({"bm25": bm25, "doc_ids": doc_ids}, f)
    print(f"índice sparse guardado en {PATH_SPARSE_INDEX}")


def load_index():
    # carga el índice bm25 y doc_ids desde la ruta fija en config
    with open(PATH_SPARSE_INDEX, "rb") as f:
        data = pickle.load(f)
    return data["bm25"], data["doc_ids"]


# test
if __name__ == "__main__":

    doc_ids, corpus_tokens = build_corpus()
    bm25 = build_index(corpus_tokens)
    print(f"índice construido sobre {len(doc_ids)} chunks")

    ejemplo_id = "i1_c0"
    idx = doc_ids.index(ejemplo_id)
    print(f"tokens de {ejemplo_id}:", corpus_tokens[idx][:30])

    save_index(bm25, doc_ids)

    bm25_reloaded, doc_ids_reloaded = load_index()
    assert doc_ids == doc_ids_reloaded
    print("índice recargado correctamente, doc_ids coincide")

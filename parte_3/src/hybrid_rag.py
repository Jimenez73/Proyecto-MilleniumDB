import pandas as pd
import millenniumdb_driver
from sentence_transformers import SentenceTransformer
from openai import OpenAI

from sparse_rag import sparse_retrieve, generar_respuesta
from config import PATH_CHUNKS, MDB_URL, API_KEY, TOP_K, RRF_POOL_SIZE

driver = millenniumdb_driver.driver(MDB_URL)
modelo_e5 = SentenceTransformer("intfloat/multilingual-e5-base")


def get_embedding(text):
    text_prefix = f"query: {text}"
    embedding = modelo_e5.encode(text_prefix, normalize_embeddings=True)
    return embedding


def dense_retrieve(query_vector, k=RRF_POOL_SIZE):
    query = f"""
    LET ?q = ?vector_q
    MATCH (?d :Embedding)
    LET ?dist = COSINE_DISTANCE(?q, ?d.value)
    ORDER BY ?dist ASC
    RETURN STR(?d) AS ?id_chunk, ?dist
    LIMIT {k}
    """
    with driver.session() as session:
        result = session.run(query, {"vector_q": query_vector})
        datos = result.data()

    return [row["id_chunk"] for row in datos]


def rrf(dense_ids, sparse_ids, k_rrf=60):
    scores = {}
    for rank, doc_id in enumerate(dense_ids, start=1):
        scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k_rrf + rank)
    for rank, doc_id in enumerate(sparse_ids, start=1):
        scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k_rrf + rank)
    return sorted(scores.keys(), key=lambda x: scores[x], reverse=True)


def obtener_df_contexto(pregunta, k=TOP_K, pool_size=RRF_POOL_SIZE):
    # corre sparse más denso, fusiona con rrf, y devuelve el df de chunks

    df_chunks = pd.read_csv(PATH_CHUNKS)

    df_sparse = sparse_retrieve(pregunta, k=pool_size)
    sparse_ids = df_sparse["id_chunk"].tolist()

    query_vector = get_embedding(pregunta)
    dense_ids = dense_retrieve(query_vector, k=pool_size)

    final_ids = rrf(dense_ids, sparse_ids)[:k]

    df_contexto = df_chunks[df_chunks["id_chunk"].isin(final_ids)].copy()
    df_contexto["orden"] = df_contexto["id_chunk"].map(
        {id_: pos for pos, id_ in enumerate(final_ids)}
    )
    df_contexto = df_contexto.sort_values("orden").drop(columns="orden").reset_index(drop=True)

    return df_contexto


# test
if __name__ == "__main__":
    cliente = OpenAI(api_key=API_KEY)
    pregunta = "¿Qué argumento en contra de la Ley 21.719 de Protección de Datos Personales?"

    df_contexto = obtener_df_contexto(pregunta)
    respuesta = generar_respuesta(pregunta, df_contexto, cliente)
    print(respuesta)
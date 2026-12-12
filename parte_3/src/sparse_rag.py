import pandas as pd
from openai import OpenAI

from vector_sparce import load_index, tokenize
from config import PATH_CHUNKS, PATH_INTERVENCIONES, API_KEY, PROMPT_SISTEM, TOP_K
import csv
csv.field_size_limit(10_000_000)

def sparse_retrieve(query, k=TOP_K):
    # recupera el top-k de chunks más relevantes para una pregunta
    # usando el índice bm25 ya construido (mismo tokenize que el corpus)

    bm25, doc_ids = load_index()
    df_chunks = pd.read_csv(PATH_CHUNKS)

    query_tokens = tokenize(query)
    scores = bm25.get_scores(query_tokens)

    top_k_idx = scores.argsort()[::-1][:k]
    top_k_ids = [doc_ids[i] for i in top_k_idx]
    top_k_scores = [scores[i] for i in top_k_idx]

    df_resultado = df_chunks[df_chunks["id_chunk"].isin(top_k_ids)].copy()
    df_resultado["orden"] = df_resultado["id_chunk"].map(
        {id_chunk: pos for pos, id_chunk in enumerate(top_k_ids)}
    )
    df_resultado = df_resultado.sort_values("orden").drop(columns="orden")
    df_resultado["score_bm25"] = df_resultado["id_chunk"].map(
        dict(zip(top_k_ids, top_k_scores))
    )

    return df_resultado.reset_index(drop=True)


def construir_contexto(df_recuperado):
    df_intervenciones = pd.read_csv(
        PATH_INTERVENCIONES,
        on_bad_lines="skip",
        engine="python"
    )

    contexto = ""
    ids_ya_incluidos = set()

    for _, row in df_recuperado.iterrows():
        id_intervencion = row["id_intervention"]

        if id_intervencion in ids_ya_incluidos:
            continue

        coincidencias = df_intervenciones.loc[
            df_intervenciones["id"] == id_intervencion, "transcription"
        ]

        if coincidencias.empty:
            # si esta intervención se perdió al leer el csv se usa el chunk como respaldo
            texto_completo = row["chunk"]
        else:
            texto_completo = coincidencias.values[0]

        contexto += f"--- Intervención [{id_intervencion}] ---\n"
        contexto += f"{texto_completo}\n\n"

        ids_ya_incluidos.add(id_intervencion)

    return contexto

def generar_respuesta(pregunta, df_recuperado, cliente):

    contexto = construir_contexto(df_recuperado)
    prompt_usuario = f"CONTEXTO DE LAS INTERVENCIONES:\n{contexto}\nPREGUNTA A RESPONDER:\n{pregunta}"

    respuesta = cliente.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": PROMPT_SISTEM},
            {"role": "user", "content": prompt_usuario},
        ],
        temperature=0.3,
    )
    return respuesta.choices[0].message.content


def rag_sparse(pregunta, cliente, k=TOP_K):
    # recupera con bm25 y genera la respuesta
    df_recuperado = sparse_retrieve(pregunta, k=k)
    respuesta = generar_respuesta(pregunta, df_recuperado, cliente)
    return respuesta, df_recuperado


# test
if __name__ == "__main__":
    cliente = OpenAI(api_key=API_KEY)

    pregunta = "¿Qué argumentos a favor y en contra surgieron sobre la reducción de la jornada laboral a 40 horas semanales?"

    respuesta, df_recuperado = rag_sparse(pregunta, cliente)

    print("Chunks recuperados:")
    print(df_recuperado[["id_chunk", "score_bm25"]])
    print("\nRespuesta:")
    print(respuesta)
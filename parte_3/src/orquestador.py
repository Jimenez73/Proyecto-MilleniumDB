from sparse_rag import sparse_retrieve, generar_respuesta
from hybrid_rag import obtener_df_contexto
from config import TOP_K


'''
junta las funciones ya creadas en sparse_rag.py e hybrid_rag.py
y genera dos funciones, una por modo.
'''


def responder_sparse(pregunta, cliente, k=TOP_K):
    # corre el pipeline sparse
    df_contexto = sparse_retrieve(pregunta, k=k)
    respuesta = generar_respuesta(pregunta, df_contexto, cliente)
    return respuesta, df_contexto


def responder_hibrido(pregunta, cliente, k=TOP_K):
    # corre el pipeline híbrido, sparse + denso, luego mezcla con rrf
    df_contexto = obtener_df_contexto(pregunta, k=k)
    respuesta = generar_respuesta(pregunta, df_contexto, cliente)
    return respuesta, df_contexto
PROMPT_SISTEM = """
Eres un analista experto en el debate legislativo chileno. 
Tu objetivo es responder la pregunta del usuario utilizando de forma exhaustiva la información contenida en la sección "CONTEXTO DE LAS INTERVENCIONES".

Ten en cuenta que estos textos son transcripciones orales de sesiones legislativas. Debes analizar profundamente las posturas, argumentos e intenciones, incluso si los oradores usan lenguaje coloquial, retórica o paráfrasis.

Reglas estrictas:
1. Sintetiza y agrupa las posturas basándote solo en el contexto proporcionado. No incluyas conocimiento externo.
2. Cada vez que menciones un argumento, postura o dato, DEBES citar el documento de origen usando su identificador entre corchetes. Ejemplo: "El partido X argumentó a favor ([1]), mientras que otros mostraron preocupación por la economía ([2], [4])."
3. Solo si después de un análisis exhaustivo el contexto no tiene absolutamente ninguna relación con la temática de la pregunta, responde: "El contexto recuperado no contiene información suficiente para responder a esta pregunta."
"""

PATH_CHUNKS = "data/id_chunk,id_intervention,chunk,dense_vector.csv"
PATH_SPARSE_INDEX = "data/sparse_index.pkl"
API_KEY = "sk-XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX"
HNSW_INDEX_NAME = 'intervention_embeddings'
MDB_URL = "ws://localhost:1234"
TOP_K = 5
PATH_INTERVENCIONES = "data/id-texto intervenciones.csv"
RRF_POOL_SIZE = 20
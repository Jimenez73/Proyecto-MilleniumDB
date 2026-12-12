# Sistema RAG y GraphRAG sobre Datos Legislativos con MillenniumDB

Sistema de preguntas y respuestas (QA) basado en generación aumentada por recuperación (RAG) sobre una colección de intervenciones en sesiones del poder legislativo chileno, desarrollado en el marco del curso *Procesamiento de Datos Masivos* (Pontificia Universidad Católica de Chile).

El proyecto implementa y evalúa distintas estrategias de recuperación de información combinando búsqueda vectorial densa, consultas sobre grafos de propiedades en **MillenniumDB** y recuperación léxica (*sparse*), manteniendo fijo el modelo generador (`gpt-4o-mini`) para aislar el impacto de cada arquitectura de recuperación.

## Arquitectura y Estrategias Implementadas

1. **Despliegue e Indexación Vectorial (MillenniumDB):**
   * Carga del grafo legislativo (nodos como `Intervention`, `Person`, `Position`, `PoliticalParty`, `Session`, `Bill`, entre otros) e indexación de *embeddings* densos (`multilingual-e5-base`, dimensión 768) mediante índices **HNSW** utilizando el *driver* oficial de MillenniumDB en Python.
2. **RAG Denso:**
   * Recuperación clásica por similitud de coseno sobre los vectores densos de las intervenciones para construir el contexto de generación.
3. **GraphRAG (Consultas Híbridas Grafo + Vector):**
   * Formulación de consultas en la sintaxis de MillenniumDB que integran búsqueda por similitud vectorial HNSW con patrones estructurales del grafo, filtros tipados (partido político, cámara, período legislativo, atributos demográficos/temporales) y agregaciones para contrastar posturas.
4. **Recuperación Sparse e Híbrida:**
   * Construcción de un recuperador basado en representaciones dispersas (*sparse*) y combinación de rankings con el recuperador denso mediante técnicas de fusión y reordenamiento (*rerank*).
5. **Evaluación Comparativa:**
   * Evaluación sistemática de pertinencia contextual sobre un conjunto de preguntas analíticas y legislativas, comparando el desempeño de cada estrategia mediante métricas agregadas y visualizaciones.

## Autoría y Distribución del Trabajo

Proyecto desarrollado en equipo de dos integrantes:

* **Sebastián Jiménez Ojeda:** Despliegue local y carga de datos en MillenniumDB, construcción de índices vectoriales HNSW mediante su *driver* en Python, implementación del pipeline de RAG denso, diseño de consultas híbridas en GraphRAG y evaluación comparativa de estrategias de recuperación. (Partes 1 y 2)
* **Maira Acevedo:** Implementación del recuperador *sparse* y del pipeline híbrido de fusión y reordenamiento. (Parte 3)

## Estructura del Repositorio

* `parte_0/` — Creación del índice HNSW y verificación.
* `parte_1-2/` — Códigos de implementación, consultas en MillenniumDB y respuestas generadas para las estrategias de RAG denso y GraphRAG.
* `parte_3/` — Códigos del recuperador *sparse* e híbrido (fusión y *rerank*), junto con las respuestas obtenidas para cada pregunta.
* `etc/` — Ayudas varias para el uso de MillenniumDB y el grafo.
* `pdf/` — Reporte técnico con decisiones de diseño, análisis comparativo y discusión de resultados. Junto al  enunciado de la tarea.

## Requisitos e Instalación

* Python 3.10+
* Instancia local de [MillenniumDB](https://github.com/MillenniumDB/MillenniumDB) en ejecución con el grafo legislativo cargado.
* Driver de Python (`millenniumdb`) y librerías científicas (`numpy`, `pandas`, `matplotlib`, `openai`).

> **Nota:** Por restricciones de tamaño y privacidad de credenciales, los archivos crudos del grafo (`.qm`), los *embeddings* precalculados y las llaves de acceso a la API se omiten en este repositorio.
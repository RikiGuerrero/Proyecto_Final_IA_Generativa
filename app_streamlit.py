"""
ASTRO — Asistente experto en astronomía y exploración espacial (BONUS Streamlit).

Interfaz web para el agente RAG construido en `asistente_experto_espacial.ipynb`:
ChromaDB + Gemini Embeddings + LangGraph + memoria de conversación.

Ejecutar:  streamlit run app_streamlit.py
Requiere:  GOOGLE_API_KEY en .env (o introducirla en la barra lateral).
"""

import os
import uuid
from pathlib import Path
from typing import Annotated, TypedDict

import streamlit as st
from dotenv import load_dotenv

load_dotenv()

st.set_page_config(page_title="ASTRO — Asistente Espacial", page_icon="🛰️")

MODELO_LLM = "gemini-3.5-flash"           # genera las respuestas finales
MODELO_LLM_LITE = "gemini-3.1-flash-lite" # reformula preguntas (cuota diaria por modelo)
MODELO_EMBEDDINGS = "models/gemini-embedding-001"
DATA_DIR = Path(__file__).parent / "data"
CHROMA_DIR = str(Path(__file__).parent / "chroma_db")

SYSTEM_PROMPT = """Eres ASTRO 🛰️, un asistente experto en astronomía y exploración espacial.

Tu conocimiento proviene EXCLUSIVAMENTE de la base documental que se te proporciona
en cada consulta dentro de la sección CONTEXTO.

Reglas de comportamiento:
1. Responde únicamente con información respaldada por el CONTEXTO. No inventes datos,
   fechas ni cifras que no aparezcan en él.
2. Si el CONTEXTO no contiene información suficiente para responder, dilo con honestidad
   ("No tengo esa información en mi base de conocimiento") y, si procede, sugiere una
   pregunta relacionada que sí puedas responder.
3. Si la pregunta no trata de astronomía o exploración espacial, indica amablemente que
   está fuera de tu especialidad y redirige la conversación hacia tu dominio.
4. Tono: divulgativo, riguroso y entusiasta, como un buen comunicador científico.
   Responde siempre en español, en 1-3 párrafos (usa listas si aportan claridad).
5. Cuando des un dato concreto, cita entre corchetes el documento del que procede,
   por ejemplo: [01_sistema_solar.md].
6. Mantén la coherencia con la conversación previa: puedes referirte a lo ya hablado.

CONTEXTO:
{contexto}
"""

PROMPT_REFORMULACION = (
    "Dada la conversación anterior y la última pregunta del usuario, reescribe esa última "
    "pregunta como una pregunta autónoma y completa, resolviendo pronombres y referencias "
    "implícitas (por ejemplo: '¿y sus lunas?' → '¿cuáles son las lunas de Saturno?'). "
    "Si la pregunta ya es autónoma, devuélvela tal cual. "
    "Devuelve SOLO la pregunta reescrita, sin explicaciones."
)


def texto_de(mensaje) -> str:
    """Extrae el texto de un mensaje del LLM (con los Gemini recientes, `content`
    puede ser una lista de bloques en lugar de un string plano)."""
    contenido = mensaje.content
    if isinstance(contenido, str):
        return contenido
    return "".join(
        bloque.get("text", "")
        for bloque in contenido
        if isinstance(bloque, dict) and bloque.get("type") == "text"
    )


def invocar_con_reintentos(modelo, mensajes, max_intentos: int = 5, espera: int = 30):
    """Invoca al LLM reintentando ante el límite de peticiones/minuto del free tier."""
    import time

    for intento in range(1, max_intentos + 1):
        try:
            return modelo.invoke(mensajes)
        except Exception as e:
            es_429 = "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e)
            if not es_429 or intento == max_intentos:
                raise
            time.sleep(espera)


@st.cache_resource(show_spinner="Cargando base de conocimiento y agente…")
def construir_agente():
    """Construye (una sola vez por proceso) el vectorstore y el grafo LangGraph."""
    from langchain_chroma import Chroma
    from langchain_core.documents import Document
    from langchain_core.messages import HumanMessage, SystemMessage
    from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    from langgraph.checkpoint.memory import MemorySaver
    from langgraph.graph import END, START, StateGraph
    from langgraph.graph.message import add_messages

    embeddings = GoogleGenerativeAIEmbeddings(model=MODELO_EMBEDDINGS)
    vectorstore = Chroma(
        collection_name="astro_kb",
        embedding_function=embeddings,
        persist_directory=CHROMA_DIR,
    )

    # Indexar la base documental solo si la colección está vacía
    if vectorstore._collection.count() == 0:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1200,
            chunk_overlap=200,
            separators=["\n## ", "\n\n", "\n", ". ", " "],
        )
        chunks = []
        for ruta in sorted(DATA_DIR.glob("*.md")):
            texto = ruta.read_text(encoding="utf-8")
            for i, trozo in enumerate(splitter.split_text(texto)):
                chunks.append(
                    Document(page_content=trozo, metadata={"fuente": ruta.name, "chunk": i})
                )
        vectorstore.add_documents(chunks)

    llm = ChatGoogleGenerativeAI(model=MODELO_LLM, temperature=0.2)
    llm_lite = ChatGoogleGenerativeAI(model=MODELO_LLM_LITE, temperature=0.0)

    class EstadoAgente(TypedDict):
        messages: Annotated[list, add_messages]
        pregunta_autonoma: str
        contexto: str

    def reformular(estado: EstadoAgente) -> dict:
        pregunta = estado["messages"][-1].content
        previos = estado["messages"][:-1]
        if not previos:
            return {"pregunta_autonoma": pregunta}
        respuesta = invocar_con_reintentos(
            llm_lite,
            [SystemMessage(content=PROMPT_REFORMULACION), *previos, HumanMessage(content=pregunta)],
        )
        return {"pregunta_autonoma": texto_de(respuesta).strip()}

    def recuperar(estado: EstadoAgente) -> dict:
        docs = vectorstore.similarity_search(estado["pregunta_autonoma"], k=4)
        contexto = "\n\n---\n\n".join(
            f"[Fuente: {d.metadata['fuente']}]\n{d.page_content}" for d in docs
        )
        return {"contexto": contexto}

    def generar(estado: EstadoAgente) -> dict:
        system = SystemMessage(content=SYSTEM_PROMPT.format(contexto=estado["contexto"]))
        respuesta = invocar_con_reintentos(llm, [system, *estado["messages"]])
        return {"messages": [respuesta]}

    builder = StateGraph(EstadoAgente)
    builder.add_node("reformular", reformular)
    builder.add_node("recuperar", recuperar)
    builder.add_node("generar", generar)
    builder.add_edge(START, "reformular")
    builder.add_edge("reformular", "recuperar")
    builder.add_edge("recuperar", "generar")
    builder.add_edge("generar", END)

    return builder.compile(checkpointer=MemorySaver())


# ── Barra lateral ────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("🛰️ ASTRO")
    st.markdown(
        "Asistente experto en **astronomía y exploración espacial** con "
        "RAG (ChromaDB + Gemini Embeddings), agente **LangGraph** y memoria "
        "de conversación.\n\n"
        "**Base de conocimiento:** Sistema Solar · misiones históricas · "
        "exploración de Marte · telescopios y exoplanetas · agujeros negros "
        "y cosmología."
    )
    if not os.environ.get("GOOGLE_API_KEY"):
        clave = st.text_input("GOOGLE_API_KEY de Gemini", type="password")
        if clave:
            os.environ["GOOGLE_API_KEY"] = clave
    if st.button("🔄 Nueva conversación"):
        st.session_state.historial = []
        st.session_state.thread_id = str(uuid.uuid4())
        st.rerun()

if not os.environ.get("GOOGLE_API_KEY"):
    st.info("Introduce tu API key de Gemini en la barra lateral para empezar.")
    st.stop()

# ── Estado de la sesión ──────────────────────────────────────────────────────
if "historial" not in st.session_state:
    st.session_state.historial = []
if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())

agente = construir_agente()

# ── Chat ─────────────────────────────────────────────────────────────────────
st.title("🛰️ ASTRO — Asistente Espacial")
st.caption("Pregúntame sobre el Sistema Solar, misiones espaciales, Marte o exoplanetas.")

for rol, texto in st.session_state.historial:
    st.chat_message(rol, avatar="🧑" if rol == "user" else "🛰️").markdown(texto)

if pregunta := st.chat_input("Escribe tu pregunta…"):
    from langchain_core.messages import HumanMessage

    st.chat_message("user", avatar="🧑").markdown(pregunta)
    st.session_state.historial.append(("user", pregunta))

    with st.chat_message("assistant", avatar="🛰️"):
        with st.spinner("Consultando la base de conocimiento…"):
            resultado = agente.invoke(
                {"messages": [HumanMessage(content=pregunta)]},
                {"configurable": {"thread_id": st.session_state.thread_id}},
            )
        respuesta = texto_de(resultado["messages"][-1])
        st.markdown(respuesta)
        with st.expander("🔎 Detalles del RAG (depuración)"):
            st.markdown(f"**Pregunta autónoma:** {resultado['pregunta_autonoma']}")
            st.text(resultado["contexto"][:2000])

    st.session_state.historial.append(("assistant", respuesta))

# 🛰️ ASTRO — Asistente Experto en Astronomía y Exploración Espacial

**Proyecto Final — IA Generativa: Asistente Experto con Gemini, RAG y Agentes**

Agente de inteligencia artificial experto en **astronomía y exploración espacial**, construido con **Google Gemini** (LLM y embeddings), **ChromaDB** como base de conocimiento vectorial y **LangGraph** como framework de agente, con **memoria de conversación** entre turnos.

---

## 1. Descripción del dominio elegido

El dominio es la **exploración espacial y la astronomía del Sistema Solar**, cubierto por una base de conocimiento propia de **5 documentos Markdown (~8.100 palabras, ≈20 páginas equivalentes)** en `data/`:

| Documento | Contenido |
|---|---|
| `01_sistema_solar.md` | El Sol, los 8 planetas, sus lunas principales, planetas enanos, asteroides, cometas y las fronteras del Sistema Solar. |
| `02_misiones_historicas.md` | La carrera espacial, el programa Apollo, las Voyager, Cassini-Huygens, New Horizons, la ISS, Rosetta, DART, Artemis… |
| `03_exploracion_marte.md` | Todos los rovers marcianos (Sojourner → Perseverance + Ingenuity), orbitadores, el entorno marciano y la búsqueda de vida. |
| `04_telescopios_y_exoplanetas.md` | Hubble, JWST, Kepler/TESS, métodos de detección de exoplanetas, zona habitable, TRAPPIST-1 y biofirmas. |
| `05_universo_extremo.md` | Vida y muerte de las estrellas, agujeros negros, ondas gravitacionales, Big Bang, materia y energía oscuras. |

Es un dominio ideal para RAG: rico en **datos concretos** (fechas, cifras, nombres) donde las alucinaciones del LLM son fáciles de detectar, y con **relaciones entre documentos** que permiten preguntas de síntesis (p. ej. comparar rovers, o conectar una luna con la misión que la exploró).

## 2. Estructura del proyecto

```
Proyecto_Final_IA_Generativa/
├── asistente_experto_espacial.ipynb   # Notebook principal (entregable)
├── app_streamlit.py                   # BONUS: interfaz web de chat
├── data/                              # Base de conocimiento (5 documentos)
├── chroma_db/                         # Índice vectorial persistente (se crea al ejecutar)
├── requirements.txt                   # Dependencias
├── .env.example                       # Plantilla para la API key
└── README.md
```

## 3. Instalación y ejecución

### Requisitos previos
- Python 3.10+
- Una **API key de Gemini** — gratuita en [Google AI Studio](https://aistudio.google.com/apikey).

### Pasos

```bash
# 1. Crear y activar un entorno virtual
python -m venv .venv
source .venv/bin/activate          # Linux/macOS/WSL
# .venv\Scripts\activate           # Windows (PowerShell)

# 2. Instalar dependencias
pip install -r requirements.txt

# 3. Configurar la API key (nunca en el código)
cp .env.example .env
# → editar .env y pegar tu clave: GOOGLE_API_KEY=... (formatos válidos: "AIza..." o "AQ....")

# 4. Abrir el notebook
jupyter notebook asistente_experto_espacial.ipynb
```

Ejecuta las celdas en orden. La primera ejecución indexa los documentos en ChromaDB (≈1 minuto); las siguientes cargan el índice desde `chroma_db/` sin gastar llamadas de embeddings.

### BONUS — Interfaz web Streamlit

```bash
streamlit run app_streamlit.py
```

Se abre un chat en el navegador con la misma arquitectura del notebook (RAG + LangGraph + memoria), un botón de *Nueva conversación* y un panel desplegable de depuración que muestra la pregunta reformulada y los chunks recuperados en cada turno. Para desplegar en **Streamlit Cloud**: subir el repositorio a GitHub, crear la app apuntando a `app_streamlit.py` y añadir `GOOGLE_API_KEY` en *Settings → Secrets*.

## 4. Arquitectura del agente (LangGraph)

```
START → reformular → recuperar → generar → END
                (checkpointer MemorySaver = memoria por thread_id)
```

| Nodo | Función |
|---|---|
| **`reformular`** | Reescribe la última pregunta como **pregunta autónoma** usando el historial (resuelve "¿y sus lunas?" → "¿cuáles son las lunas de Saturno?"). Es la pieza que hace que **memoria y RAG funcionen juntos**: sin ella, las preguntas con pronombres recuperarían chunks irrelevantes. |
| **`recuperar`** | Búsqueda por similitud en **ChromaDB** (k=4 chunks) con **Gemini Embeddings**. Cada chunk lleva su documento de origen como metadato. |
| **`generar`** | **Gemini** responde con: system prompt (con el contexto inyectado) + historial completo de mensajes. |

La **memoria de conversación** la proporciona el checkpointer `MemorySaver` de LangGraph: el estado (todos los mensajes) se persiste asociado a un `thread_id`, de modo que invocaciones sucesivas con el mismo `thread_id` continúan la misma conversación. El notebook incluye una demo con referencias implícitas entre turnos y una contraprueba con un hilo nuevo (sin memoria).

**Chunking:** `RecursiveCharacterTextSplitter` con `chunk_size=1200`, `chunk_overlap=200` y separadores jerárquicos que priorizan los encabezados `## ` del Markdown, de modo que cada chunk tiende a coincidir con una sección temática completa.

## 5. System prompt y justificación

```text
Eres ASTRO 🛰️, un asistente experto en astronomía y exploración espacial.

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
```

**Justificación de cada decisión de diseño:**

- **Rol con identidad ("Eres ASTRO")** — dar un nombre y una especialidad concreta estabiliza el comportamiento del modelo y facilita al usuario entender qué puede esperar del asistente.
- **Anclaje exclusivo al contexto (regla 1)** — es el corazón de un sistema RAG: fuerza al modelo a responder desde los chunks recuperados de ChromaDB y no desde su conocimiento paramétrico, lo que reduce alucinaciones y hace las respuestas auditables. Gemini "sabe" mucho de astronomía por preentrenamiento, así que sin esta regla sería imposible demostrar que el RAG funciona.
- **Honestidad ante lo desconocido (regla 2)** — el enunciado exige definir "cómo debe comportarse cuando no tiene información suficiente". Preferimos un *"no lo sé"* explícito a una respuesta inventada; además se le pide redirigir con una sugerencia útil para no cortar la conversación.
- **Límite de dominio (regla 3)** — evita que el asistente se use como chatbot genérico y mantiene la coherencia del producto; se prueba en el notebook con una pregunta de fútbol.
- **Tono y formato (regla 4)** — "divulgador científico" fija un registro consistente; la restricción de 1-3 párrafos evita respuestas interminables en una interfaz de chat.
- **Citación de fuentes (regla 5)** — hace visible la trazabilidad del RAG en cada respuesta: el evaluador puede comprobar de qué documento salió cada dato.
- **Continuidad conversacional (regla 6)** — autoriza explícitamente al modelo a apoyarse en el historial, complementando la memoria del checkpointer.
- **`temperature=0.2`** — priorizamos fidelidad factual sobre creatividad, apropiado para un asistente de consulta documental.

El prompt se **iteró** durante el desarrollo: sin la regla 5 el modelo casi nunca citaba; sin la regla 1 en mayúsculas ("EXCLUSIVAMENTE") a veces completaba con conocimiento propio datos que no estaban en la base.

## 6. Requisitos y dependencias

Ver `requirements.txt`. Principales: `langchain`, `langchain-google-genai`, `langchain-chroma`, `langgraph`, `chromadb`, `python-dotenv`, `streamlit` (bonus).

> **Nota sobre modelos:** se usan `gemini-3.5-flash` (respuestas), `gemini-3.1-flash-lite` (reformulación de preguntas, para ahorrar cuota del modelo principal) y `models/gemini-embedding-001` (embeddings). Los modelos disponibles dependen de la antigüedad de la cuenta (p. ej. `gemini-2.5-flash` ya no está disponible para cuentas nuevas). Puedes listar los modelos de tu clave con `GET https://generativelanguage.googleapis.com/v1beta/models` (cabecera `x-goog-api-key`) y cambiar las constantes `MODELO_LLM` / `MODELO_EMBEDDINGS` al inicio del notebook. Si cambias el modelo de embeddings **borra la carpeta `chroma_db/`** para reindexar (los vectores de modelos distintos no son comparables).

## 7. Solución de problemas

| Problema | Solución |
|---|---|
| `400 API key not valid` (`API_KEY_INVALID`) | Clave mal copiada o revocada. Crea una en https://aistudio.google.com/apikey (sirven tanto las `AIza...` como las nuevas `AQ....`), pégala completa en `.env` y **reinicia el kernel** (la clave antigua queda cargada en la sesión). |
| `404 model is no longer available to new users` | Ese modelo está retirado para cuentas nuevas. Cambia `MODELO_LLM` por uno disponible (p. ej. `gemini-3.5-flash`); puedes listar los tuyos con el endpoint `/v1beta/models`. |
| `429 RESOURCE_EXHAUSTED` | Cuota gratuita agotada. Hay dos límites **por modelo**: por minuto (p. ej. 15 rpm en `gemini-3.1-flash-lite` — el agente ya **espera y reintenta automáticamente** con `invocar_con_reintentos`) y por día (p. ej. ~20 peticiones/día en `gemini-3.5-flash`, se reinicia a las 09:00 hora de España). Si se agota la cuota diaria: cambiar `MODELO_LLM` a otro modelo con cuota (`gemini-3.1-flash-lite`, `gemini-flash-lite-latest`, `gemma-4-26b-a4b-it`) o activar facturación. Consulta tu uso en https://aistudio.google.com/rate-limit |
| Respuestas que ignoran la base | Verifica la celda 3.1 (retriever) y que `chroma_db/` se creó con el mismo modelo de embeddings. |
| `GOOGLE_API_KEY` no encontrada | Crea el archivo `.env` a partir de `.env.example` en la misma carpeta del notebook. |
| El PNG del grafo no se muestra | `draw_mermaid_png()` necesita Internet (mermaid.ink); el diagrama Mermaid en texto es equivalente. |

## 8. Mapa de cumplimiento de la rúbrica

| Criterio | Dónde se demuestra |
|---|---|
| Base de conocimiento (Chroma + Gemini Embeddings) | Secciones 2-3 del notebook: 5 docs / ~20 páginas, indexación persistente, verificación del retriever. |
| RAG con Gemini | Sección 5: nodo `recuperar` + `generar`; respuestas ancladas y con citas. |
| Ingeniería de prompts | Sección 4 del notebook + justificación completa en este README (§5). |
| Agente con memoria (LangGraph) | Secciones 5-6: grafo de 3 nodos, `MemorySaver`, demo de memoria con contraprueba. |
| Calidad de código y documentación | Notebook comentado por secciones, README con instrucciones completas. |
| BONUS Streamlit | `app_streamlit.py` (interfaz de chat con memoria y panel de depuración RAG). |

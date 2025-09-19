import os
import json
from datetime import datetime
from typing import List, Optional

# --- Nuevas importaciones ---
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import uvicorn

# --- Importaciones de LangChain Modificadas ---
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_google_genai import GoogleGenerativeAIEmbeddings # MODIFICADO
from langchain_google_genai import ChatGoogleGenerativeAI      # MODIFICADO
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# --- Cargar variables de entorno ---
load_dotenv() # NUEVO: Carga la API key desde el archivo .env

# --- Configuración Inicial ---
PDF_PATH = "PromptSystem.pdf"
VECTOR_STORE_PATH = "faiss_index"
CHAT_HISTORY_DIR = "chat_histories"

# Crear directorio para historiales si no existe
os.makedirs(CHAT_HISTORY_DIR, exist_ok=True)

# --- Modelos Pydantic (Sin cambios) ---
class ChatMessage(BaseModel):
    role: str
    content: str

class ChatRequest(BaseModel):
    message: str
    user_id: str
    chat_id: Optional[str] = None
    chat_history: Optional[List[ChatMessage]] = []

class ChatHistoryRequest(BaseModel):
    user_id: str
    chat_id: str

class SaveChatRequest(BaseModel):
    user_id: str
    chat_id: str
    messages: List[dict]
    title: Optional[str] = None

# --- Inicialización de FastAPI (Sin cambios) ---
app = FastAPI(
    title="Asistente Legal RAG API con Historial",
    description="Una API para interactuar con un asistente legal basado en el Código del Trabajo de Honduras con soporte para historial de chats.",
    version="2.0.0"
)

# --- Configuración de CORS (Sin cambios) ---
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Variables globales ---
# MODIFICADO: Ahora almacenaremos el retriever y la cadena por separado
rag_chain = None
retriever = None

# --- Funciones de gestión de historial (Sin cambios, son robustas) ---
def get_chat_file_path(user_id: str, chat_id: str) -> str:
    """Genera la ruta del archivo para un chat específico"""
    return os.path.join(CHAT_HISTORY_DIR, f"{user_id}_{chat_id}.json")

def get_user_chats_index_path(user_id: str) -> str:
    """Genera la ruta del archivo índice de chats de un usuario"""
    return os.path.join(CHAT_HISTORY_DIR, f"{user_id}_index.json")

def load_chat_history(user_id: str, chat_id: str) -> List[dict]:
    """Carga el historial de un chat específico"""
    try:
        chat_file = get_chat_file_path(user_id, chat_id)
        if os.path.exists(chat_file):
            with open(chat_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
                return data.get('messages', [])
        return []
    except Exception as e:
        print(f"Error cargando historial del chat {chat_id}: {e}")
        return []

def save_chat_history(user_id: str, chat_id: str, messages: List[dict], title: Optional[str] = None):
    """Guarda el historial de un chat"""
    try:
        chat_file = get_chat_file_path(user_id, chat_id)
        
        chat_data = {
            "chat_id": chat_id,
            "user_id": user_id,
            "messages": messages,
            "updated_at": datetime.now().isoformat(),
            "title": title or "Nueva conversación"
        }
        
        if os.path.exists(chat_file):
            with open(chat_file, 'r', encoding='utf-8') as f:
                existing_data = json.load(f)
                chat_data["created_at"] = existing_data.get("created_at", datetime.now().isoformat())
                if not title:
                    chat_data["title"] = existing_data.get("title", "Nueva conversación")
        else:
            chat_data["created_at"] = datetime.now().isoformat()
        
        with open(chat_file, 'w', encoding='utf-8') as f:
            json.dump(chat_data, f, ensure_ascii=False, indent=2)
        
        update_user_chats_index(user_id, chat_id, chat_data["title"], chat_data["updated_at"])
        
        print(f"Historial guardado para chat {chat_id}")
        
    except Exception as e:
        print(f"Error guardando historial del chat {chat_id}: {e}")

def update_user_chats_index(user_id: str, chat_id: str, title: str, updated_at: str):
    """Actualiza el índice de chats de un usuario"""
    try:
        index_file = get_user_chats_index_path(user_id)
        
        if os.path.exists(index_file):
            with open(index_file, 'r', encoding='utf-8') as f:
                index_data = json.load(f)
        else:
            index_data = {"user_id": user_id, "chats": []}
        
        chat_exists = False
        for chat in index_data["chats"]:
            if chat["chat_id"] == chat_id:
                chat["title"] = title
                chat["updated_at"] = updated_at
                chat_exists = True
                break
        
        if not chat_exists:
            index_data["chats"].append({
                "chat_id": chat_id,
                "title": title,
                "updated_at": updated_at
            })
        
        index_data["chats"].sort(key=lambda x: x["updated_at"], reverse=True)
        
        with open(index_file, 'w', encoding='utf-8') as f:
            json.dump(index_data, f, ensure_ascii=False, indent=2)
            
    except Exception as e:
        print(f"Error actualizando índice de chats para usuario {user_id}: {e}")

def get_user_chats_list(user_id: str) -> List[dict]:
    """Obtiene la lista de chats de un usuario"""
    try:
        index_file = get_user_chats_index_path(user_id)
        if os.path.exists(index_file):
            with open(index_file, 'r', encoding='utf-8') as f:
                index_data = json.load(f)
                return index_data.get("chats", [])
        return []
    except Exception as e:
        print(f"Error obteniendo lista de chats para usuario {user_id}: {e}")
        return []

def delete_chat_history(user_id: str, chat_id: str) -> bool:
    """Elimina un chat específico"""
    try:
        chat_file = get_chat_file_path(user_id, chat_id)
        if os.path.exists(chat_file):
            os.remove(chat_file)
        
        index_file = get_user_chats_index_path(user_id)
        if os.path.exists(index_file):
            with open(index_file, 'r', encoding='utf-8') as f:
                index_data = json.load(f)
            
            index_data["chats"] = [chat for chat in index_data["chats"] if chat["chat_id"] != chat_id]
            
            with open(index_file, 'w', encoding='utf-8') as f:
                json.dump(index_data, f, ensure_ascii=False, indent=2)
        
        print(f"Chat {chat_id} eliminado correctamente")
        return True
        
    except Exception as e:
        print(f"Error eliminando chat {chat_id}: {e}")
        return False

# --- Lógica RAG (MODIFICADA Y MEJORADA) ---
def setup_rag_pipeline():
    """
    Configura el pipeline de RAG usando Google Gemini.
    """
    # MODIFICADO: Usamos los embeddings de Google. Son rápidos y eficientes.
    # El modelo "text-embedding-004" es el más reciente y potente.
    embeddings = GoogleGenerativeAIEmbeddings(model="models/text-embedding-004")
    
    if os.path.exists(VECTOR_STORE_PATH):
        print("Cargando la base de datos vectorial existente...")
        vector_store = FAISS.load_local(
            VECTOR_STORE_PATH, 
            embeddings, 
            allow_dangerous_deserialization=True
        )
        print("Base de datos cargada.")
    else:
        print("Creando nueva base de datos vectorial...")
        if not os.path.exists(PDF_PATH):
            raise FileNotFoundError(f"El archivo PDF no se encontró en la ruta: {PDF_PATH}")
        
        loader = PyMuPDFLoader(PDF_PATH)
        documents = loader.load()
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
        chunks = text_splitter.split_documents(documents)
        print(f"Creando embeddings para {len(chunks)} fragmentos de texto...")
        
        vector_store = FAISS.from_documents(chunks, embeddings)
        vector_store.save_local(VECTOR_STORE_PATH)
        print(f"Base de datos vectorial guardada en '{VECTOR_STORE_PATH}'.")
    
    # Devolvemos el retriever para usarlo en la cadena
    return vector_store.as_retriever(search_kwargs={'k': 3}) # k=3 busca los 3 chunks más relevantes

def create_qa_chain(retriever_instance):
    """
    Crea la cadena de Pregunta-Respuesta (QA) usando LangChain Expression Language (LCEL).
    """
    # MODIFICADO: Usamos el modelo gemini-1.5-flash. Es increíblemente rápido y económico.
    # La temperatura se ajusta para respuestas más deterministas y factuales.
    llm = ChatGoogleGenerativeAI(model="gemini-1.5-flash", temperature=0.3)
    
    # El prompt no necesita cambios, está muy bien definido.
    prompt_template = """
    Eres un asistente legal experto en el derecho laboral de Honduras. 
    Tu única fuente de conocimiento es el Código del Trabajo de Honduras. 
    Responde de manera formal, clara y concisa.
    
    Basándote únicamente en el siguiente contexto extraído del Código del Trabajo de Honduras, proporciona una respuesta clara y precisa a la pregunta del usuario.
    Si la respuesta se encuentra en el contexto, respóndela de forma breve, citando el artículo correspondiente cuando sea posible.
    Si la respuesta NO se encuentra en el contexto, responde únicamente con una frase corta y concisa indicando que no pudiste encontrar la información.

    Reglas adicionales:
        - No hables de temas ajenos a la legislación laboral.
        - No inventes información ni des opiniones legales.
        - Sé amable, corto y conciso.
        - Si te preguntan sobre algo no relacionado con leyes laborales, responde que no se ha encontrado la información.

    Contexto: 
    {context}
    
    Pregunta: 
    {question}
    """
    
    QA_PROMPT = PromptTemplate(template=prompt_template, input_variables=["context", "question"])

    def format_docs(docs):
        # Función para unir el contenido de los documentos recuperados en un solo string
        return "\n\n---\n\n".join([d.page_content for d in docs])

    # NUEVO: Construcción de la cadena con LCEL. Es más legible y modular.
    # 1. RunnablePassthrough() toma la pregunta del usuario.
    # 2. Se la pasa al retriever para obtener los documentos (`retriever | format_docs`).
    # 3. El contexto (documentos formateados) y la pregunta se pasan al prompt.
    # 4. El prompt formateado se pasa al LLM.
    # 5. La salida del LLM se parsea a un string.
    rag_chain_lcel = (
        {"context": retriever_instance | format_docs, "question": RunnablePassthrough()}
        | QA_PROMPT
        | llm
        | StrOutputParser()
    )
    
    return rag_chain_lcel

# --- Evento de Arranque ---
@app.on_event("startup")
def startup_event():
    """Inicializa el pipeline RAG al arrancar la API"""
    global rag_chain, retriever
    print("Iniciando el pipeline RAG...")
    try:
        if os.getenv("GOOGLE_API_KEY") is None:
            raise ValueError("La variable de entorno GOOGLE_API_KEY no está configurada.")
        
        retriever = setup_rag_pipeline()
        rag_chain = create_qa_chain(retriever)
        print("¡Pipeline RAG listo y operativo! 🚀")
    except Exception as e:
        print(f"Error durante la inicialización del pipeline RAG: {e}")
        rag_chain = None
        retriever = None

# --- Endpoints de la API ---
@app.get("/status")
def get_status():
    """Verificar el estado del servicio"""
    if rag_chain and retriever:
        return {"status": "ready"}
    else:
        return {"status": "loading_error"}

@app.post("/chat")
def chat_with_rag(request: ChatRequest):
    """Endpoint principal para chat con soporte de historial"""
    if not rag_chain or not retriever:
        raise HTTPException(status_code=503, detail="El servicio no está disponible. El pipeline RAG no se ha inicializado.")
    
    print(f"Pregunta recibida: {request.message}")
    print(f"Chat ID: {request.chat_id}")
    print(f"Usuario: {request.user_id}")
    
    try:
        # MODIFICADO: Invocamos la cadena LCEL. Es más simple.
        answer = rag_chain.invoke(request.message)
        
        # Opcional: Si aún quieres los documentos fuente, puedes recuperarlos por separado.
        source_documents = retriever.invoke(request.message)
        sources_text = ""
        if source_documents:
            # Lógica para mostrar fuentes solo si la respuesta fue útil
            if "no se ha" not in answer.lower() and "no encontré" not in answer.lower():
                sources_text = "\n\n---\n\n".join([doc.page_content for doc in source_documents])

        return {"response": answer, "sources": sources_text}

    except Exception as e:
        print(f"Error durante la invocación del chain: {e}")
        raise HTTPException(status_code=500, detail="Ocurrió un error al procesar tu pregunta.")

# --- Endpoints de Historial (Sin cambios) ---
@app.get("/chats/{user_id}")
def get_user_chats(user_id: str):
    try:
        chats = get_user_chats_list(user_id)
        return {"chats": chats}
    except Exception as e:
        raise HTTPException(status_code=500, detail="Error al obtener los chats")

@app.get("/chat/{user_id}/{chat_id}")
def get_chat_history_endpoint(user_id: str, chat_id: str):
    try:
        messages = load_chat_history(user_id, chat_id)
        return {"messages": messages}
    except Exception as e:
        raise HTTPException(status_code=500, detail="Error al obtener el historial del chat")

@app.post("/chat/save")
def save_chat_endpoint(request: SaveChatRequest):
    try:
        save_chat_history(request.user_id, request.chat_id, request.messages, request.title)
        return {"success": True, "message": "Chat guardado correctamente"}
    except Exception as e:
        raise HTTPException(status_code=500, detail="Error al guardar el chat")

@app.delete("/chat/{user_id}/{chat_id}")
def delete_chat_endpoint(user_id: str, chat_id: str):
    try:
        success = delete_chat_history(user_id, chat_id)
        if success:
            return {"success": True, "message": "Chat eliminado correctamente"}
        else:
            raise HTTPException(status_code=500, detail="Error al eliminar el chat")
    except Exception as e:
        raise HTTPException(status_code=500, detail="Error al eliminar el chat")

@app.get("/")
def read_root():
    return {
        "message": "Asistente Legal RAG API con Historial",
        "version": "2.0.0",
        "status": "ready" if rag_chain and retriever else "loading_error"
    }

# --- Ejecución del servidor ---
if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)

from flask import Flask, request, jsonify
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from pathlib import Path
import sys

# Configuration
EMBED_MODEL = "HarishMaths/Hotel-Policy-Embedding"

BASE_DIR = Path.cwd() / "backend_files"
sys.path.insert(0, str(BASE_DIR))

VECTORSTORE_PATH = BASE_DIR / "faiss_index"

# Import RAG utilities
from rag_utils import retrieve, rag

# Initialize Flask
rag_api = Flask("Aurora Stay API")

# Load embeddings
embeddings = HuggingFaceEmbeddings(
    model_name=EMBED_MODEL,
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True},
)

# Load FAISS vector store
vectorstore = FAISS.load_local(
    str(VECTORSTORE_PATH),
    embeddings,
    allow_dangerous_deserialization=True
)

print(f"Vectors stored: {vectorstore.index.ntotal}")


# Validate incoming requests
def get_request_data():
    data = request.get_json(silent=True)

    if not isinstance(data, dict):
        return None, (jsonify({
            "error": "A valid JSON object is required."
        }), 400)

    query = data.get("query")

    if not isinstance(query, str) or not query.strip():
        return None, (jsonify({
            "error": "A non-empty query is required."
        }), 400)

    return data, None


# Extract RAG parameters
def get_rag_parameters(data):
    return {
        "query": data["query"].strip(),
        "k": data.get("k", 2),
        "model_name": data.get("model_name", "gpt-4o-mini"),
        "temperature": data.get("temperature", 0.0),
        "top_p": data.get("top_p", 1.0),
        "max_tokens": data.get("max_tokens", 512),
        "vectorstore": vectorstore
    }


# Default route
@rag_api.get("/")
def home():
    return "Welcome to the Aurora Stay RAG API!"


# Retrieve relevant chunks
@rag_api.post("/v1/relevant_chunks")
def relevant_chunks():

    data, error = get_request_data()
    if error:
        return error

    params = get_rag_parameters(data)

    chunks = retrieve(
        query=params["query"],
        k=params["k"],
        vectorstore=vectorstore
    )

    return jsonify({
        "query": params["query"],
        "k": params["k"],
        "relevant_chunks": chunks
    })


# Answer with relevant chunks
@rag_api.post("/v1/answer_with_relevant_chunks")
def answer_with_relevant_chunks():

    data, error = get_request_data()
    if error:
        return error

    params = get_rag_parameters(data)

    answer, chunks = rag(**params)

    return jsonify({
        "query": params["query"],
        "k": params["k"],
        "model_name": params["model_name"],
        "temperature": params["temperature"],
        "top_p": params["top_p"],
        "max_tokens": params["max_tokens"],
        "relevant_chunks": chunks,
        "answer": answer
    })


# Answer only
@rag_api.post("/v1/answer")
def answer():

    data, error = get_request_data()
    if error:
        return error

    params = get_rag_parameters(data)

    generated_answer, _ = rag(**params)

    return jsonify({
        "answer": generated_answer
    })


# Run Flask application
if __name__ == "__main__":
    rag_api.run(debug=False)

from langchain_openai import OpenAIEmbeddings
from pydantic import SecretStr

import os

OLLAMA_MODEL = "qwen2.5:3b" # "llama3.1"
OLLAMA_MODEL_TEMPERATURE = 0.3

TODO_DB = "./data/todos.db"

MEMORY_PATTERNS = {
    "identity": [
        "my name is",
        "i am a",
        "i work as",
        "i live in",
        "i'm from",
    ],
    "preferences": [
        "i prefer",
        "i like",
        "i love",
        "i hate",
        "my favorite",
        "i usually",
        "i always",
        "i never",
    ],
    "goals": [
        "i plan to",
        "i will",
        "i need to",
        "remind me",
        "don't forget",
        "add to my todo",
    ]
}

MAX_LOOP = 5
SHORT_TERM_WINDOW = 12

PERSIST_DIR = './chroma_db'
COLLECTION_NAME = "clawbot_collection"
EMBEDDING_MODEL = "text-embedding-3-small"

OPENAI_API_KEY = os.environ.get('OPENAI_API_KEY') or ValueError("OPENAI_API_KEY is not set in environment variables.")

TAVILY_API_KEY = os.environ.get('TAVILY_API_KEY') or ValueError("TAVILY_API_KEY is not set in environment variables.")

EMBEDDER = OpenAIEmbeddings(
    model=EMBEDDING_MODEL,
    api_key=SecretStr(OPENAI_API_KEY),
)

MAX_TAVILY_SEARCH_RESULTS = 4

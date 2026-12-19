"""Configuration, accès MongoDB et client LLM partagés."""

import hashlib
import json
import os
import re

from dotenv import load_dotenv
from openai import OpenAI
from pymongo import ASCENDING, MongoClient
from pymongo.collection import Collection

load_dotenv()

OLLAMA_URL = os.getenv("OLLAMA_SERVICE_URL", "host.docker.internal")
OLLAMA_PORT = os.getenv("OLLAMA_PORT", "11434")
MODEL = os.getenv("OLLAMA_MODEL")
CLASSIFIER_MODEL = os.getenv("CLASSIFIER_MODEL") or MODEL
LLM_TIMEOUT = int(os.getenv("LLM_TIMEOUT", "900"))

MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017")
MONGO_DB = os.getenv("MONGO_DB", "french_exercises")
COLLECTION = "exercises"


def get_llm() -> OpenAI:
    return OpenAI(
        base_url=f"http://{OLLAMA_URL}:{OLLAMA_PORT}/v1",
        api_key="ollama",
        timeout=LLM_TIMEOUT,
    )


def get_collection() -> Collection:
    client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=5000)
    col = client[MONGO_DB][COLLECTION]
    col.create_index("content_hash", unique=True)                       # anti-doublon
    col.create_index([("status", ASCENDING), ("level", ASCENDING),
                      ("grammar_point", ASCENDING)])                    # recherche
    return col


def content_hash(question: str) -> str:
    return hashlib.sha256(question.lower().strip().encode("utf-8")).hexdigest()


def extract_json(raw: str):
    """Retire <think>…</think> et les fences markdown, puis décode le 1er JSON trouvé."""
    text = re.sub(r"<think>.*?</think>", "", raw or "", flags=re.DOTALL)
    text = text.replace("```json", "").replace("```", "").strip()
    decoder = json.JSONDecoder()
    for i, ch in enumerate(text):
        if ch in "{[":
            try:
                obj, _ = decoder.raw_decode(text[i:])
                return obj
            except json.JSONDecodeError:
                continue
    return None

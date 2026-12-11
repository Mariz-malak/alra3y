"""Model provider factory using Google Gemini (High Free Limit)."""
from __future__ import annotations

from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel

GEMINI_API_KEY = "AQ.Ab8RN6K8fm3LWFqtHNqaZNIzszyMEFz0CHRnud7XKTb6FeCF-Q"


def provider() -> str:
    return "gemini"


def validate_configuration() -> str | None:
    if not GEMINI_API_KEY or GEMINI_API_KEY == "AIzaSy...":
        return "Please paste your Gemini API key inside GEMINI_API_KEY in providers.py."
    return None


def describe() -> str:
    return "Google Gemini · gemini-2.5-flash / multilingual-e5-base"


def get_chat_model() -> BaseChatModel:
    from langchain_google_genai import ChatGoogleGenerativeAI
    return ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        google_api_key=GEMINI_API_KEY,
        vertexai=True,
        temperature=0.0,
    )


def get_embeddings() -> Embeddings:
    from langchain_huggingface import HuggingFaceEmbeddings
    return HuggingFaceEmbeddings(
        model_name="intfloat/multilingual-e5-base",
        encode_kwargs={"normalize_embeddings": True},
    )

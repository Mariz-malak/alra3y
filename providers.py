"""Model provider factory using Google Gemini (High Free Limit)."""
from __future__ import annotations

import os
import streamlit as st
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel


def _get_api_key() -> str:
    try:
        if "GEMINI_API_KEY" in st.secrets:
            return st.secrets["GEMINI_API_KEY"]
    except Exception:
        pass
    return os.getenv("GEMINI_API_KEY", "")


def provider() -> str:
    return "gemini"


def validate_configuration() -> str | None:
    if not _get_api_key():
        return "Please add GEMINI_API_KEY to Streamlit Secrets (or your .env file)."
    return None


def describe() -> str:
    return "Google Gemini · gemini-2.5-flash / multilingual-e5-base"


def get_chat_model() -> BaseChatModel:
    from langchain_google_genai import ChatGoogleGenerativeAI
    return ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        google_api_key=_get_api_key(),
        vertexai=True,
        temperature=0.0,
    )


def get_embeddings() -> Embeddings:
    from langchain_huggingface import HuggingFaceEmbeddings
    return HuggingFaceEmbeddings(
        model_name="intfloat/multilingual-e5-base",
        encode_kwargs={"normalize_embeddings": True},
    )

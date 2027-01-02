import os

import groq
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, ConfigDict, Field, field_validator


load_dotenv()  # Load environment variables from .env file

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CHAT_MODEL = "openai/gpt-oss-20b"

# The embedding model, vector store, and Groq client are created on first use,
# not at import time. That way the module (and the API) can be imported and
# tested without GROQ_API_KEY, and nothing is loaded until a request needs it.
_retriever = None
_llm = None


DB_DIR = "chroma_db"


def get_retriever():
    global _retriever
    if _retriever is None:
        embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
        db = Chroma(persist_directory=DB_DIR, embedding_function=embeddings)
        _retriever = db.as_retriever(search_kwargs={"k": 4})
    return _retriever


def get_llm():
    global _llm
    if _llm is None:
        _llm = ChatGroq(model=CHAT_MODEL, temperature=0)
    return _llm


prompt_template = ChatPromptTemplate.from_template(
    "Answer using ONLY the context below. If the answer isn't in it, say you don't know.\n\n"
    "Context:\n{context}\n\nQuestion: {question}"
)

NO_NOTES_MESSAGE = (
    "No notes have been indexed yet. Add PDF files to data/ and run python ingest.py."
)


def has_groq_key() -> bool:
    return bool(os.environ.get("GROQ_API_KEY", "").strip())


def collect_sources(chunks) -> list[dict]:
    """Source file and 1-based page for each non-blank chunk, without repeating a page."""
    if not chunks:
        return []
    sources = []
    seen = set()
    for c in chunks:
        text = getattr(c, "page_content", None)
        if not isinstance(text, str) or not text.strip():
            continue
        raw_meta = getattr(c, "metadata", None)
        meta = raw_meta if isinstance(raw_meta, dict) else {}
        raw_page = meta.get("page")
        page_idx = (
            raw_page
            if isinstance(raw_page, int) and not isinstance(raw_page, bool) and raw_page >= 0
            else 0
        )
        raw_source = meta.get("source")
        source = (
            raw_source.strip()
            if isinstance(raw_source, str) and raw_source.strip()
            else "Unknown source"
        )
        entry = {
            "source": source,
            "page": page_idx + 1,
        }
        key = (entry["source"], entry["page"])
        if key not in seen:
            seen.add(key)
            sources.append(entry)
    return sources


def _join_context(chunks) -> str:
    parts = []
    for c in chunks:
        text = getattr(c, "page_content", None)
        if isinstance(text, str) and text.strip():
            parts.append(text)
    return "\n\n".join(parts)


def _normalize_answer_content(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        pieces = []
        for item in content:
            if isinstance(item, str):
                pieces.append(item)
            elif isinstance(item, dict) and isinstance(item.get("text"), str):
                pieces.append(item["text"])
        return "".join(pieces)
    return "" if content is None else str(content)


def ask(question: str, *, retriever=None) -> dict:
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must not be blank")
    question = question.strip()
    chunks = (get_retriever() if retriever is None else retriever).invoke(question)
    context = _join_context(chunks or [])
    if not context:
        # Nothing indexed: don't spend a model call on an empty context.
        return {"answer": NO_NOTES_MESSAGE, "sources": []}
    answer = (prompt_template | get_llm()).invoke({"context": context, "question": question})
    return {
        "answer": _normalize_answer_content(getattr(answer, "content", "")),
        "sources": collect_sources(chunks)
    }

class QuizQuestion(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    question: str = Field(min_length=1)
    choices: list[str] = Field(description="Exactly 4 answer options", min_length=4, max_length=4)
    answer_index: int = Field(description="Index 0-3 of the correct choice", ge=0, le=3, strict=True)
    explanation: str = Field(min_length=1)

    @field_validator("choices")
    @classmethod
    def choices_not_blank(cls, values: list[str]) -> list[str]:
        cleaned = [v.strip() for v in values]
        if any(not v for v in cleaned):
            raise ValueError("each quiz choice must not be blank")
        return cleaned

class Quiz(BaseModel):
    questions: list[QuizQuestion]

quiz_prompt = ChatPromptTemplate.from_template(
    "Using ONLY the context below, write {n} multiple-choice questions about: {topic}.\n"
    "Each question has exactly 4 choices and one correct answer.\n\n"
    "Context:\n{context}"
)

class InvalidQuizError(ValueError):
    """Raised when the model returns an empty or malformed quiz payload."""


def make_quiz(topic: str, n: int=3) -> dict:
    if not isinstance(topic, str) or not topic.strip():
        raise ValueError("topic must not be blank")
    topic = topic.strip()
    if isinstance(n, bool) or not isinstance(n, int) or not (1 <= n <= 10):
        raise ValueError("n must be an integer between 1 and 10")
    chunks = get_retriever().invoke(topic)
    context = _join_context(chunks or [])
    if not context:
        return {"questions": []}
    from langchain_core.exceptions import OutputParserException
    from pydantic import ValidationError

    quiz_llm = get_llm().with_structured_output(Quiz)
    try:
        quiz = (quiz_prompt | quiz_llm).invoke({"context": context, "topic": topic, "n": n})
    except (ValidationError, OutputParserException) as exc:
        raise InvalidQuizError("The model did not return a valid quiz.") from exc
    if not isinstance(quiz, Quiz) or not quiz.questions:
        raise InvalidQuizError("The model did not return a valid quiz.")
    return {"questions": [q.model_dump() for q in quiz.questions[:n]]}


def groq_error_message(exc: groq.GroqError) -> str:
    """Plain-language explanation of a Groq failure, shared by the API and the CLIs."""
    if isinstance(exc, groq.AuthenticationError):
        return "Groq rejected the API key. Check that GROQ_API_KEY in .env is set to a valid key."
    if isinstance(exc, groq.RateLimitError):
        return "Groq rate limit reached. Wait a moment and try again."
    if isinstance(exc, groq.APIConnectionError):  # also covers APITimeoutError
        return "Could not reach the Groq API. Check your internet connection and try again."
    if not has_groq_key():
        return "GROQ_API_KEY is not set. Copy .env.example to .env and add your Groq API key."
    return "The Groq API returned an error. Try again later."

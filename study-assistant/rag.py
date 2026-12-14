from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field


load_dotenv()  # Load environment variables from .env file

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CHAT_MODEL = "openai/gpt-oss-20b"

# The embedding model, vector store, and Groq client are created on first use,
# not at import time. That way the module (and the API) can be imported and
# tested without GROQ_API_KEY, and nothing is loaded until a request needs it.
_retriever = None
_llm = None


def get_retriever():
    global _retriever
    if _retriever is None:
        embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
        db = Chroma(persist_directory="chroma_db", embedding_function=embeddings)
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


def collect_sources(chunks) -> list[dict]:
    """Source file and 1-based page for each chunk, without repeating a page."""
    sources = []
    seen = set()
    for c in chunks:
        entry = {
            "source": c.metadata.get("source", "Unknown source"),
            "page": c.metadata.get("page", 0) + 1,
        }
        key = (entry["source"], entry["page"])
        if key not in seen:
            seen.add(key)
            sources.append(entry)
    return sources


def ask(question: str) -> dict:
    chunks = get_retriever().invoke(question)
    if not chunks:
        # Nothing indexed: don't spend a model call on an empty context.
        return {"answer": NO_NOTES_MESSAGE, "sources": []}
    context = "\n\n".join([c.page_content for c in chunks])
    answer = (prompt_template | get_llm()).invoke({"context": context, "question": question})
    return {
        "answer": answer.content,
        "sources": collect_sources(chunks)
    }

class QuizQuestion(BaseModel):
    question: str
    choices: list[str] = Field(description="Exactly 4 answer options", min_length=4, max_length=4)
    answer_index: int = Field(description="Index 0-3 of the correct choice", ge=0, le=3)
    explanation: str

class Quiz(BaseModel):
    questions: list[QuizQuestion]

quiz_prompt = ChatPromptTemplate.from_template(
    "Using ONLY the context below, write {n} multiple-choice questions about: {topic}.\n"
    "Each question has exactly 4 choices and one correct answer.\n\n"
    "Context:\n{context}"
)

def make_quiz(topic: str, n: int=3) -> dict:
    chunks = get_retriever().invoke(topic)
    if not chunks:
        return {"questions": []}
    context = "\n\n".join([c.page_content for c in chunks])
    quiz_llm = get_llm().with_structured_output(Quiz)
    quiz = (quiz_prompt | quiz_llm).invoke({"context": context, "topic": topic, "n": n})
    return quiz.model_dump()

from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field


load_dotenv()  # Load environment variables from .env file


embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
db = Chroma(persist_directory="chroma_db", embedding_function=embeddings)
retriever = db.as_retriever(search_kwargs={"k": 4})
llm = ChatGroq(model="openai/gpt-oss-20b", temperature=0)

prompt_template = ChatPromptTemplate.from_template(
    "Answer using ONLY the context below. If the answer isn't in it, say you don't know.\n\n"
    "Context:\n{context}\n\nQuestion: {question}"
)

def ask(question: str) -> dict:
    chunks = retriever.invoke(question)
    context = "\n\n".join([c.page_content for c in chunks])
    answer = (prompt_template | llm).invoke({"context": context, "question": question})
    sources = [
        {
            "source": c.metadata.get("source", "Unknown source"),
            "page": c.metadata.get("page", 0) + 1
        }
        for c in chunks
    ]
    return {
        "answer": answer.content,
        "sources": sources
    }

class QuizQuestion(BaseModel):
    question: str
    choices: list[str] = Field(description="Exactly 4 answer options")
    answer_index: int = Field(description ="Index 0-3 of the correct choice")
    explanation: str 

class Quiz(BaseModel):
    questions: list[QuizQuestion]

quiz_prompt = ChatPromptTemplate.from_template(
    "Using ONLY the context below, write {n} multiple-choice questions about: {topic}.\n"
    "Each question has exactly 4 choices and one correct answer.\n\n"
    "Context:\n{context}"
)

quiz_llm = llm.with_structured_output(Quiz)

def make_quiz(topic: str, n: int=3) -> dict:
    chunks = retriever.invoke(topic)
    context = "\n\n".join([c.page_content for c in chunks])
    quiz = (quiz_prompt | quiz_llm).invoke({"context": context, "topic": topic, "n": n})
    return quiz.model_dump()


from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate


load_dotenv()  # Load environment variables from .env file


embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
db = Chroma(persist_directory="chroma_db", embedding_function=embeddings)
retriever = db.as_retriever(search_kwargs={"k": 4})

llm = ChatGroq(model="openai/gpt-oss-20b", temperature=0)
prompt_template = ChatPromptTemplate.from_template(
    "You are a helpful assistant. Use the following context to answer the question.\n\n"
    "Answer using ONLY the context below. If the answer isn't in it, say you don't know.\n\n"
    "Context:\n{context}\n\n"
    "Question: {question}\n"
    "Answer:"
)

while True:
    question = input("Enter your question (or 'exit' to quit): ")
    if question.lower() == "exit":
        break

    chunks = retriever.invoke(question)
    context = "\n".join([c.page_content for c in chunks])

    answer = (prompt_template | llm).invoke({"context": context, "question": question})
    print(f"Answer: {answer.content}")

    print("\nSources:")
    for c in chunks:
        print(f"- {c.metadata.get('source', 'Unknown source')} (page {c.metadata.get('page', 0) + 1})")
        
from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma


DATA_DIR = Path("data")
DB_DIR = "chroma_db"


def load_chunks(data_dir: Path | None = None):
    if data_dir is None:
        data_dir = DATA_DIR  # looked up at call time
    docs = []
    for pdf in sorted(data_dir.glob("*.pdf")):
        docs.extend(PyPDFLoader(str(pdf)).load())
    print(f"Loaded {len(docs)} documents from PDF files.")

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.split_documents(docs)
    print(f"Split documents into {len(chunks)} chunks.")
    return chunks


def main() -> None:
    chunks = load_chunks()
    if not chunks:
        # Keep the existing index instead of replacing it with an empty one.
        print(f"No PDF text found in {DATA_DIR}/. Add PDF notes there and run ingest again.")
        return

    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

    # Rebuild the index from scratch so re-running ingest does not store
    # duplicate copies of the same chunks.
    Chroma(persist_directory=DB_DIR, embedding_function=embeddings).delete_collection()
    Chroma.from_documents(chunks, embeddings, persist_directory=DB_DIR)
    print(f"Stored {len(chunks)} chunks in Chroma database at {DB_DIR}.")


if __name__ == "__main__":
    main()

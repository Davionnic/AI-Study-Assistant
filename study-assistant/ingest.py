from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

from rag import DB_DIR


DATA_DIR = Path("data")


def load_chunks(data_dir: Path | None = None):
    if data_dir is None:
        data_dir = DATA_DIR  # looked up at call time
    docs = []
    pdfs = sorted(
        (p for p in data_dir.iterdir() if p.is_file() and p.suffix.lower() == ".pdf"),
        key=lambda p: p.name.lower(),
    ) if data_dir.is_dir() else []
    for pdf in pdfs:
        try:
            docs.extend(PyPDFLoader(str(pdf)).load())
        except Exception as exc:
            print(f"Skipping unreadable PDF {pdf.name}: {exc}")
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

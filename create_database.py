import os
import fitz
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document


def load_pdfs(folder_path):
    if not os.path.exists(folder_path):
        raise FileNotFoundError(f"Folder not found: {folder_path}")

    all_pages = []

    for file in os.listdir(folder_path):
        if file.lower().endswith(".pdf"):
            pdf_path = os.path.join(folder_path, file)

            with fitz.open(pdf_path) as doc:
                for page_num, page in enumerate(doc):
                    text = page.get_text("text").strip()

                    if text:
                        all_pages.append({
                            "source": file,
                            "page": page_num + 1,
                            "text": text
                        })

    return all_pages


pages = load_pdfs("data")
print("Total pages loaded:", len(pages))


# splitter
splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)


def chunk_all(pages):
    chunks = []

    for item in pages:
        text_chunks = splitter.split_text(item["text"])

        for chunk in text_chunks:
            chunks.append({
                "text": chunk,
                "source": item["source"],
                "page": item["page"]
            })

    return chunks


pages = load_pdfs("data")
chunks = chunk_all(pages)

print("Total chunks:", len(chunks))


# Embeddings
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


# Convert dicts → Documents
docs = [
    Document(
        page_content=c["text"],
        metadata={
            "source": c["source"],
            "page": c["page"]
        }
    )
    for c in chunks
]


# Store in vector database
vectorstore = Chroma.from_documents(
    documents=docs,
    embedding=embedding_model,
    persist_directory="chroma_db"
)

print("Vector DB created successfully!")
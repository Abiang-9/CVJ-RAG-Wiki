import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.io import ROOT

CHUNK_SIZE = 1024
CHUNK_OVERLAP = 200
EMBEDDING_MODEL = "BAAI/bge-m3"


def build_index(document_dir, persist_dir):
    from llama_index.core import Document, SimpleVectorStore, StorageContext, VectorStoreIndex
    from llama_index.core.node_parser import SentenceSplitter
    from llama_index.embeddings.huggingface import HuggingFaceEmbedding

    document_dir = Path(document_dir)
    persist_dir = Path(persist_dir)
    documents = []
    for path in sorted(document_dir.glob("*.txt")):
        text = path.read_text(encoding="utf-8").strip()
        if text:
            documents.append(Document(text=text, metadata={"source": path.name}))
    if not documents:
        raise FileNotFoundError(f"No text documents found in {document_dir}")

    splitter = SentenceSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    nodes = splitter.get_nodes_from_documents(documents)
    embed_model = HuggingFaceEmbedding(
        model_name=EMBEDDING_MODEL, trust_remote_code=True, normalize=True
    )
    vector_store = SimpleVectorStore()
    storage_context = StorageContext.from_defaults(vector_store=vector_store)
    index = VectorStoreIndex(
        nodes=nodes,
        embed_model=embed_model,
        storage_context=storage_context,
        show_progress=True,
    )
    index.storage_context.persist(persist_dir=str(persist_dir))
    return len(nodes)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    count = build_index(args.root / "data" / "documents", args.root / "artifacts" / "rag_index")
    print(f"Indexed {count} chunks")


if __name__ == "__main__":
    main()

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.io import ROOT, load_questions, write_json

TOP_K = 10
EMBEDDING_MODEL = "BAAI/bge-m3"


def retrieve_all(persist_dir, questions_by_type):
    from llama_index.core import StorageContext, load_index_from_storage
    from llama_index.embeddings.huggingface import HuggingFaceEmbedding

    embed_model = HuggingFaceEmbedding(
        model_name=EMBEDDING_MODEL, trust_remote_code=True, normalize=True
    )
    storage_context = StorageContext.from_defaults(persist_dir=str(persist_dir))
    index = load_index_from_storage(storage_context, embed_model=embed_model)
    retriever = index.as_retriever(similarity_top_k=TOP_K)
    results = []
    for question_type, questions in questions_by_type.items():
        for item in questions:
            nodes = retriever.retrieve(item["question"])
            retrieved = []
            for rank, node in enumerate(nodes[:TOP_K], 1):
                retrieved.append({
                    "rank": rank,
                    "source": node.node.metadata.get("source", "unknown"),
                    "text": node.node.get_content(),
                    "score": float(node.score) if node.score is not None else None,
                })
            results.append({
                "question_type": question_type,
                "question_id": item["id"],
                "condition": "rag",
                "items": retrieved,
            })
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    questions = {kind: load_questions(args.root, kind) for kind in ("open", "mcq")}
    results = retrieve_all(args.root / "artifacts" / "rag_index", questions)
    target = args.root / "data" / "retrieval" / "rag.json"
    write_json(target, results)
    print(f"Saved {len(results)} fixed retrieval records to {target}")


if __name__ == "__main__":
    main()

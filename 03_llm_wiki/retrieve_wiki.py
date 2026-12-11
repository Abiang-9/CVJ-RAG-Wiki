import argparse
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.io import ROOT, load_questions, write_json

TOP_K = 10
EMBEDDING_MODEL = "BAAI/bge-m3"


def split_h2_sections(path):
    text = Path(path).read_text(encoding="utf-8")
    parts = re.split(r"(?m)(?=^##\s+)", text)
    sections = []
    for part in parts:
        part = part.strip()
        if not part.startswith("## "):
            continue
        title = part.splitlines()[0].lstrip("#").strip()
        sections.append({"source": Path(path).name, "title": title, "text": part})
    return sections


def load_sections(wiki_dir):
    sections = []
    for path in sorted(Path(wiki_dir).glob("*.md")):
        sections.extend(split_h2_sections(path))
    if not sections:
        raise ValueError("No level-two Wiki sections found")
    return sections


def retrieve_all(wiki_dir, questions_by_type):
    from sentence_transformers import SentenceTransformer

    sections = load_sections(wiki_dir)
    model = SentenceTransformer(EMBEDDING_MODEL, trust_remote_code=True)
    section_vectors = model.encode(
        [section["text"] for section in sections],
        normalize_embeddings=True,
        show_progress_bar=True,
    )
    results = []
    for question_type, questions in questions_by_type.items():
        query_vectors = model.encode(
            [item["question"] for item in questions],
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        similarities = np.asarray(query_vectors) @ np.asarray(section_vectors).T
        for item, scores in zip(questions, similarities):
            top_indices = np.argsort(-scores)[:TOP_K]
            retrieved = []
            for rank, index in enumerate(top_indices, 1):
                section = sections[int(index)]
                retrieved.append({"rank": rank, **section, "score": float(scores[index])})
            results.append({
                "question_type": question_type,
                "question_id": item["id"],
                "condition": "wiki",
                "items": retrieved,
            })
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    questions = {kind: load_questions(args.root, kind) for kind in ("open", "mcq")}
    results = retrieve_all(args.root / "data" / "wiki", questions)
    target = args.root / "data" / "retrieval" / "wiki.json"
    write_json(target, results)
    print(f"Saved {len(results)} fixed retrieval records to {target}")


if __name__ == "__main__":
    main()

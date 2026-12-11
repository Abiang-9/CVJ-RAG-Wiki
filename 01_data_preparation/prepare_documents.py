import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.io import ROOT, read_json


def normalize_text(text):
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip() + "\n"


def extract_pdfs(source_dir, output_dir):
    import fitz

    source_dir = Path(source_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    pdf_files = sorted(source_dir.glob("*.pdf"))
    if not pdf_files:
        raise FileNotFoundError(f"No PDF files found in {source_dir}")
    manifest = []
    for pdf_path in pdf_files:
        with fitz.open(pdf_path) as document:
            text = "\n\n".join(page.get_text() for page in document)
        target = output_dir / f"{pdf_path.stem}.txt"
        target.write_text(normalize_text(text), encoding="utf-8")
        manifest.append({"source_file": pdf_path.name, "text_file": target.name})
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def validate_questions(root, allow_small=False):
    root = Path(root)
    open_questions = read_json(root / "data" / "questions" / "open_questions.json")
    mcq_questions = read_json(root / "data" / "questions" / "mcq_questions.json")
    if not allow_small:
        assert len(open_questions) == 75, "Expected 75 open-ended questions"
        assert len(mcq_questions) == 50, "Expected 50 multiple-choice questions"
    assert len({item["id"] for item in open_questions}) == len(open_questions)
    assert len({item["id"] for item in mcq_questions}) == len(mcq_questions)
    for item in open_questions:
        assert item["question"].strip() and item["reference_answer"].strip()
    for item in mcq_questions:
        assert set(item["options"]) == {"A", "B", "C", "D"}
        assert item["answer"] in {"A", "B", "C", "D"}
    return {"open_questions": len(open_questions), "mcq_questions": len(mcq_questions)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--allow-small", action="store_true")
    args = parser.parse_args()
    extract_pdfs(args.root / "data" / "source_pdfs", args.root / "data" / "documents")
    counts = validate_questions(args.root, args.allow_small)
    print(json.dumps({"status": "ok", **counts}))


if __name__ == "__main__":
    main()

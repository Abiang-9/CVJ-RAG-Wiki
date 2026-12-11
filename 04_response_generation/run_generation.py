import argparse
import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.io import ROOT, load_questions, read_json, require_env
from prompts import CONDITIONS, build_prompt, extract_mcq_answer, extract_open_answer

TEMPERATURE = 1.0
MAX_TOKENS = 8192


def make_client(model_config):
    from openai import OpenAI

    if model_config["provider"] == "ollama":
        base_url = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434/v1")
        return OpenAI(base_url=base_url, api_key="ollama")
    return OpenAI(
        base_url=require_env(model_config["base_url_env"]),
        api_key=require_env(model_config["api_key_env"]),
    )


def retrieval_lookup(root):
    lookup = {}
    for condition in ("rag", "wiki"):
        path = root / "data" / "retrieval" / f"{condition}.json"
        for record in read_json(path):
            key = (record["question_type"], str(record["question_id"]))
            lookup[(condition, *key)] = record["items"]
    return lookup


def generate_for_model(model_config, questions_by_type, retrieval, output_path, limit=None):
    client = make_client(model_config)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with output_path.open("w", encoding="utf-8") as handle:
        for question_type, questions in questions_by_type.items():
            selected = questions[:limit] if limit else questions
            for question in selected:
                for condition in CONDITIONS:
                    items = [] if condition == "baseline" else retrieval.get(
                        (condition, question_type, str(question["id"])), []
                    )
                    if condition != "baseline" and len(items) != 10:
                        raise ValueError(
                            f"Expected 10 fixed items for {question_type}/{question['id']}/{condition}"
                        )
                    prompt = build_prompt(question, question_type, condition, items)
                    response = client.chat.completions.create(
                        model=model_config["model"],
                        messages=[{"role": "user", "content": prompt}],
                        temperature=TEMPERATURE,
                        max_tokens=MAX_TOKENS,
                    )
                    raw = (response.choices[0].message.content or "").strip()
                    answer = extract_open_answer(raw) if question_type == "open" else extract_mcq_answer(raw)
                    record = {
                        "id": f"{model_config['name']}|{condition}|{question_type}|{question['id']}",
                        "model": model_config["name"],
                        "condition": condition,
                        "question_type": question_type,
                        "question_id": question["id"],
                        "question": question["question"],
                        "raw_response": raw,
                        "answer": answer,
                    }
                    if question_type == "mcq":
                        record["reference_answer"] = question["answer"]
                        record["correct"] = int(answer == question["answer"])
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                    handle.flush()
                    count += 1
    return count


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--model", help="Run only the model with this display name")
    parser.add_argument("--limit", type=int, help="Run only the first questions of each type")
    args = parser.parse_args()
    models = read_json(args.root / "config" / "models.json")
    if args.model:
        models = [model for model in models if model["name"] == args.model]
        if not models:
            raise ValueError(f"Unknown model: {args.model}")
    questions = {kind: load_questions(args.root, kind) for kind in ("open", "mcq")}
    retrieval = retrieval_lookup(args.root)
    for model in models:
        safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", model["name"])
        output = args.root / "outputs" / "responses" / f"{safe_name}.jsonl"
        count = generate_for_model(model, questions, retrieval, output, args.limit)
        print(f"{model['name']}: saved {count} responses to {output}")


if __name__ == "__main__":
    main()

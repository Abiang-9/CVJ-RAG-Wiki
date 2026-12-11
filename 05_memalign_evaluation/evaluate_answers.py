import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.io import ROOT, read_json, read_jsonl, write_jsonl
from judge_prompts import ALLOWED_SCORES
from train_memalign import EXPERTS, configure_api, make_base_judge

DIMENSIONS = ("accuracy", "hallucination")


def load_responses(root, limit=None):
    records = []
    for path in sorted((root / "outputs" / "responses").glob("*.jsonl")):
        records.extend(item for item in read_jsonl(path) if item["question_type"] == "open")
    records.sort(key=lambda item: item["id"])
    return records[:limit] if limit else records


def guided_judges(root, base_url):
    from mlflow.genai.scorers.base import Scorer

    judges = {}
    for expert in EXPERTS:
        for dimension in DIMENSIONS:
            path = root / "artifacts" / "memalign" / expert / f"{dimension}_judge.json"
            judges[expert, dimension] = Scorer.model_validate(read_json(path))
    return judges


def evaluate(root, mode, limit=None):
    base_url = configure_api()
    import mlflow

    mlflow.set_tracking_uri(f"sqlite:///{(root / 'artifacts' / 'memalign' / 'mlflow.db').as_posix()}")
    mlflow.set_experiment(f"cvj_{mode}_answer_evaluation")
    if mode == "guided":
        judges = guided_judges(root, base_url)
    else:
        judges = {
            ("control", dimension): make_base_judge("control", dimension, base_url, control=True)
            for dimension in DIMENSIONS
        }
    responses = load_responses(root, limit)
    questions = read_json(root / "data" / "questions" / "open_questions.json")
    references = {str(item["id"]): item["reference_answer"] for item in questions}
    output = []
    for index, response in enumerate(responses, 1):
        reference = references[str(response["question_id"])]
        result = {
            "id": response["id"],
            "model": response["model"],
            "condition": response["condition"],
            "question_id": response["question_id"],
            "answer": response["answer"],
        }
        for (expert, dimension), judge in judges.items():
            feedback = judge(
                inputs={"question": response["question"], "reference": reference},
                outputs=response["answer"],
            )
            score = int(feedback.value)
            if score not in ALLOWED_SCORES[dimension]:
                raise ValueError(f"Invalid {dimension} score for {response['id']}: {score}")
            result[f"{dimension}_{expert}"] = score
            result[f"{dimension}_{expert}_rationale"] = feedback.rationale
        output.append(result)
        if index % 25 == 0 or index == len(responses):
            print(f"Evaluated {index}/{len(responses)} responses")
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--mode", choices=("guided", "control"), default="guided")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    output = evaluate(args.root, args.mode, args.limit)
    target = args.root / "outputs" / "evaluation" / f"{args.mode}_scores.jsonl"
    write_jsonl(target, output)
    print(f"Saved {len(output)} evaluated responses to {target}")


if __name__ == "__main__":
    main()

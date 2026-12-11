import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.io import ROOT, read_json, read_jsonl, require_env, write_json
from judge_prompts import CLARITY_RANKING_PROMPT
from train_memalign import configure_api

JUDGE_MODEL = "Llama-4-Maverick"
CONDITION_ORDER = {"baseline": 0, "rag": 1, "wiki": 2}


def load_responses(root):
    responses = []
    for path in sorted((root / "outputs" / "responses").glob("*.jsonl")):
        responses.extend(item for item in read_jsonl(path) if item["question_type"] == "open")
    return responses


def frozen_rules(root, expert):
    path = root / "artifacts" / "memalign" / expert / "clarity_judge.json"
    payload = read_json(path)
    memory = payload["memory_augmented_judge_data"].get("semantic_memory", [])
    rules = []
    for item in memory:
        rules.append(item.get("guideline_text", "") if isinstance(item, dict) else str(item))
    return "\n".join(f"- {rule}" for rule in rules if rule.strip())


def parse_json_object(text):
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("No JSON object in ranking response")
    return json.loads(text[start:end + 1])


def build_groups(responses, model_order):
    groups = defaultdict(list)
    for response in responses:
        groups[str(response["question_id"])].append(response)
    ordered = []
    order_map = {name: index for index, name in enumerate(model_order)}
    for question_id, group in sorted(groups.items()):
        if len(group) != 27:
            raise ValueError(f"Expected 27 answers for question {question_id}, found {len(group)}")
        group.sort(key=lambda item: (
            order_map[item["model"]],
            CONDITION_ORDER[item["condition"]],
            item["id"],
        ))
        ordered.append((question_id, group))
    return ordered


def rank_one(client, question_id, group, anchors, rules_a, rules_b):
    anonymous = []
    for index, response in enumerate(group, 1):
        anonymous.append(f"R{index:02d}::{response['answer']}")
    prompt = CLARITY_RANKING_PROMPT.format(
        anchors=json.dumps(anchors, ensure_ascii=False),
        rules_a=rules_a,
        rules_b=rules_b,
        question=group[0]["question"],
        anonymous_answers="\n".join(anonymous),
    )
    response = client.chat.completions.create(
        model=JUDGE_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
        max_tokens=8192,
        response_format={"type": "json_object"},
    )
    parsed = parse_json_object(response.choices[0].message.content or "")
    ranks = parsed.get("ranks", {})
    expected = {f"R{index:02d}" for index in range(1, 28)}
    if set(ranks) != expected:
        raise ValueError(f"Incomplete blind identifiers for question {question_id}")
    if any(type(value) is not int or not 1 <= value <= 27 for value in ranks.values()):
        raise ValueError(f"Invalid ranks for question {question_id}")
    assignments = []
    for index, item in enumerate(group, 1):
        blind_id = f"R{index:02d}"
        assignments.append({
            "response_id": item["id"],
            "blind_id": blind_id,
            "rank": ranks[blind_id],
        })
    return {"question_id": question_id, "assignments": assignments}


def run(root, mode):
    from openai import OpenAI

    configure_api()
    client = OpenAI(
        api_key=require_env("EVALUATION_API_KEY"),
        base_url=require_env("EVALUATION_API_BASE_URL"),
    )
    anchors = read_json(root / "data" / "expert_feedback" / "clarity_anchors.json")
    if len(anchors) != 3 or {int(item["score"]) for item in anchors} != {0, 1, 2}:
        raise ValueError("Exactly three fixed clarity anchors with scores 0, 1 and 2 are required")
    rules_a = frozen_rules(root, "expert_A") if mode == "guided" else ""
    rules_b = frozen_rules(root, "expert_B") if mode == "guided" else ""
    models = [item["name"] for item in read_json(root / "config" / "models.json")]
    groups = build_groups(load_responses(root), models)
    results = []
    for question_id, group in groups:
        result = rank_one(client, question_id, group, anchors, rules_a, rules_b)
        result["mode"] = mode
        results.append(result)
        print(f"Ranked question {question_id}")
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--mode", choices=("guided", "control"), default="guided")
    args = parser.parse_args()
    results = run(args.root, args.mode)
    target = args.root / "outputs" / "evaluation" / f"clarity_{args.mode}.json"
    write_json(target, results)
    print(f"Saved {len(results)} question rankings to {target}")


if __name__ == "__main__":
    main()

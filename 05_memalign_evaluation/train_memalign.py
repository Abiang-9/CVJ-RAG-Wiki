import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.io import ROOT, read_json, require_env, write_json
from judge_prompts import ALLOWED_SCORES, BASE_INSTRUCTIONS

JUDGE_MODEL = "openai:/Llama-4-Maverick"
REFLECTION_MODEL = "openai:/GLM-5.3"
EMBEDDING_MODEL = "openai:/text-embedding-3-small"
EXPERTS = ("expert_A", "expert_B")
DIMENSIONS = ("accuracy", "clarity", "hallucination")


def configure_api():
    os.environ["OPENAI_API_KEY"] = require_env("EVALUATION_API_KEY")
    os.environ["OPENAI_BASE_URL"] = require_env("EVALUATION_API_BASE_URL")
    return os.environ["OPENAI_BASE_URL"].rstrip("/") + "/chat/completions"


def make_base_judge(expert, dimension, base_url, control=False):
    from mlflow.genai.judges import make_judge

    prefix = "control" if control else expert
    return make_judge(
        name=f"cvj_{prefix}_{dimension}",
        instructions=BASE_INSTRUCTIONS[dimension],
        model=JUDGE_MODEL,
        feedback_value_type=int,
        base_url=base_url,
        inference_params={"temperature": 0, "max_tokens": 8192},
    )


def prepare_traces(records, expert, dimension):
    import mlflow
    from mlflow.entities import AssessmentSource, AssessmentSourceType

    experiment = mlflow.set_experiment(f"cvj_memalign_{expert}_{dimension}")
    traces = []
    for record in records:
        if record["expert"] != expert or record["dimension"] != dimension:
            continue
        score = int(record["score"])
        if score not in ALLOWED_SCORES[dimension] or not str(record["rationale"]).strip():
            raise ValueError(f"Invalid expert feedback: {record['id']}")
        with mlflow.start_span(name=f"medical_answer_{record['id']}") as span:
            span.set_inputs({
                "question": record["question"],
                "reference": record["reference_answer"],
            })
            span.set_outputs(record["answer"])
            mlflow.update_current_trace(tags={"record_id": str(record["id"])})
            trace_id = span.trace_id
        mlflow.log_feedback(
            trace_id=trace_id,
            name=f"cvj_{expert}_{dimension}",
            value=score,
            source=AssessmentSource(AssessmentSourceType.HUMAN, source_id=expert),
            rationale=record["rationale"],
        )
        traces.append(trace_id)
    mlflow.flush_trace_async_logging()
    if not traces:
        raise ValueError(f"No feedback records for {expert}/{dimension}")
    return experiment, traces


def align_one(root, records, expert, dimension, batch_size):
    from mlflow.genai.judges.optimizers import MemAlignOptimizer
    from mlflow.genai.scorers.base import Scorer

    base_url = configure_api()
    import mlflow

    mlflow.set_tracking_uri(f"sqlite:///{(root / 'artifacts' / 'memalign' / 'mlflow.db').as_posix()}")
    experiment, trace_ids = prepare_traces(records, expert, dimension)
    traces = mlflow.search_traces(
        experiment_ids=[experiment.experiment_id],
        return_type="list",
    )
    by_id = {trace.info.trace_id: trace for trace in traces}
    ordered_traces = [by_id[trace_id] for trace_id in trace_ids]
    judge = make_base_judge(expert, dimension, base_url)
    for start in range(0, len(ordered_traces), batch_size):
        optimizer = MemAlignOptimizer(
            reflection_lm=REFLECTION_MODEL,
            retrieval_k=5,
            embedding_model=EMBEDDING_MODEL,
            embedding_dim=1536,
        )
        judge = judge.align(
            traces=ordered_traces[start:start + batch_size],
            optimizer=optimizer,
        )
        target = root / "artifacts" / "memalign" / expert / f"{dimension}_judge.json"
        write_json(target, judge.model_dump())
    aligned = Scorer.model_validate(read_json(target))
    memory = aligned.model_dump()["memory_augmented_judge_data"]
    return {
        "expert": expert,
        "dimension": dimension,
        "records": len(ordered_traces),
        "semantic_guidelines": len(memory.get("semantic_memory", [])),
        "episodic_cases": len(memory.get("episodic_trace_ids", [])),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--expert", choices=EXPERTS)
    parser.add_argument("--dimension", choices=DIMENSIONS)
    parser.add_argument("--batch-size", type=int, default=50)
    args = parser.parse_args()
    records = read_json(args.root / "data" / "expert_feedback" / "feedback.json")
    experts = (args.expert,) if args.expert else EXPERTS
    dimensions = (args.dimension,) if args.dimension else DIMENSIONS
    summaries = []
    for expert in experts:
        for dimension in dimensions:
            summaries.append(align_one(args.root, records, expert, dimension, args.batch_size))
            print(summaries[-1])
    write_json(args.root / "artifacts" / "memalign" / "training_summary.json", summaries)


if __name__ == "__main__":
    main()

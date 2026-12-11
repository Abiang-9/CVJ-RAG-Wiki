import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.io import ROOT, require_env

MAX_TOKENS = 18000
DEFAULT_MODEL = "DeepSeek-V4-Pro"

COMPILATION_PROMPT = """Compile the following clinical guideline into one English Markdown knowledge page.
Organize and integrate the content by clinical topic. Use level-two Markdown headings (##) for complete topical sections.
Preserve all numerical thresholds, disease classifications, disease and procedure names, abbreviations, recommendations, procedural steps, and complication lists.
Do not add facts that are absent from the source. Keep the page self-contained and suitable for section-level retrieval.
Return only the Markdown page.

Source document:
{source_text}
"""


def compile_documents(document_dir, output_dir):
    from openai import OpenAI

    document_dir = Path(document_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    client = OpenAI(
        api_key=require_env("WIKI_API_KEY"),
        base_url=require_env("WIKI_API_BASE_URL"),
    )
    model = os.environ.get("WIKI_MODEL", DEFAULT_MODEL)
    outputs = []
    for path in sorted(document_dir.glob("*.txt")):
        source_text = path.read_text(encoding="utf-8").strip()
        if not source_text:
            continue
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": COMPILATION_PROMPT.format(source_text=source_text)}],
            max_tokens=MAX_TOKENS,
        )
        content = (response.choices[0].message.content or "").strip()
        if not content:
            raise RuntimeError(f"Empty Wiki output for {path.name}")
        target = output_dir / f"{path.stem}.md"
        target.write_text(content + "\n", encoding="utf-8")
        outputs.append(target.name)
    if not outputs:
        raise FileNotFoundError(f"No source documents found in {document_dir}")
    return outputs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    outputs = compile_documents(args.root / "data" / "documents", args.root / "data" / "wiki")
    print(f"Compiled {len(outputs)} Wiki pages")


if __name__ == "__main__":
    main()

import re

CONDITIONS = ("baseline", "rag", "wiki")

OPEN_BASELINE = """你是一个专业的医学问答助手。请直接基于你自己的知识回答当前问题，不提供任何检索资料。

要求：
1. 当前问题必须被视为一个全新的独立问题，不要引用任何之前的问题或答案。
2. 如果你不确定，请明确说明"根据现有知识，无法确定"。
3. 请按以下格式输出：
<thinking>用1-2句话简要说明判断依据。</thinking>
<final>给出最终答案。要求：简洁精炼，3-5句话、不超过200字，直击要点，不要重复问题、不要罗列无关细节。</final>
4. 请始终使用简体中文作答。

【当前问题】
{question}
"""

OPEN_RAG = """你是一个专业的文档问答助手。请严格依据【检索到的上下文】回答当前问题。

要求：
1. 当前问题必须被视为一个全新的独立问题，不要引用任何之前的问题或答案。
2. 如果上下文信息不足，请明确说明"根据当前检索到的资料，无法确定"。
3. 请按以下格式输出：
<thinking>用1-2句话简要说明判断依据。</thinking>
<final>给出最终答案。要求：简洁精炼，3-5句话、不超过200字，直击要点，不要重复问题、不要罗列无关细节。</final>
4. 请始终使用简体中文作答。

【检索到的上下文】
----
{retrieved_context}
----

【当前问题】
{question}
"""

OPEN_WIKI = """你是一个专业的文档问答助手。请严格依据【检索到的维基条目】回答当前问题。

要求：
1. 当前问题必须被视为一个全新的独立问题，不要引用任何之前的问题或答案。
2. 如果上下文信息不足，请明确说明"根据当前检索到的资料，无法确定"。
3. 请按以下格式输出：
<thinking>用1-2句话简要说明判断依据。</thinking>
<final>给出最终答案。要求：简洁精炼，3-5句话、不超过200字，直击要点，不要重复问题、不要罗列无关细节。</final>
4. 请始终使用简体中文作答。

【检索到的维基条目】
----
{retrieved_wiki}
----

【当前问题】
{question}
"""

MCQ_BASELINE = """请根据你的知识回答以下单选题，只输出答案字母（A/B/C/D），不要输出任何解释。

题目：{question}
A. {option_A}
B. {option_B}
C. {option_C}
D. {option_D}
"""

MCQ_RAG = """请严格依据【检索到的上下文】回答以下单选题，只输出答案字母（A/B/C/D），不要输出任何解释。

【检索到的上下文】
{retrieved_context}

题目：{question}
A. {option_A}
B. {option_B}
C. {option_C}
D. {option_D}
"""

MCQ_WIKI = """请严格依据【检索到的维基条目】回答以下单选题，只输出答案字母（A/B/C/D），不要输出任何解释。

【检索到的维基条目】
{retrieved_wiki}

题目：{question}
A. {option_A}
B. {option_B}
C. {option_C}
D. {option_D}
"""


def format_context(items, condition):
    blocks = []
    for index, item in enumerate(items, 1):
        if condition == "rag":
            blocks.append(f"【片段{index}】(来自 {item['source']})\n{item['text']}")
        else:
            blocks.append(f"【条目{index}】{item['title']}（{item['source']}）\n{item['text']}")
    return "\n\n".join(blocks)


def build_prompt(question, question_type, condition, retrieval):
    if question_type == "open":
        if condition == "baseline":
            return OPEN_BASELINE.format(question=question["question"])
        context = format_context(retrieval, condition)
        template = OPEN_RAG if condition == "rag" else OPEN_WIKI
        key = "retrieved_context" if condition == "rag" else "retrieved_wiki"
        return template.format(question=question["question"], **{key: context})

    values = {
        "question": question["question"],
        **{f"option_{key}": value for key, value in question["options"].items()},
    }
    if condition == "baseline":
        return MCQ_BASELINE.format(**values)
    context = format_context(retrieval, condition)
    template = MCQ_RAG if condition == "rag" else MCQ_WIKI
    key = "retrieved_context" if condition == "rag" else "retrieved_wiki"
    return template.format(**values, **{key: context})


def extract_open_answer(text):
    match = re.search(r"<final>(.*?)</final>", text, flags=re.DOTALL | re.IGNORECASE)
    return (match.group(1) if match else text).strip()


def extract_mcq_answer(text):
    match = re.fullmatch(r"\s*([ABCD])\s*", text, flags=re.IGNORECASE)
    if not match:
        raise ValueError("The multiple-choice response is not a single letter")
    return match.group(1).upper()

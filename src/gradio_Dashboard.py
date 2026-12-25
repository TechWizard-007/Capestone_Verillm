# src/gradio_Dashboard.py
import json
import time
from datetime import datetime
from pathlib import Path
from typing import Dict

import gradio as gr
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_ollama import ChatOllama
from langgraph.graph import END, START, StateGraph
from typing_extensions import TypedDict

load_dotenv()

# ------------------------------------------------------------------
# 1. Paths & Configs (rename "rubrics" -> "configs" when you're ready!)
# ------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
CONFIG_DIR = BASE_DIR / "configs"  # <-- change to "rubrics" if not renamed yet
OUT_DIR = BASE_DIR / "Experimental_Log"

models_cfg = json.loads((CONFIG_DIR / "models.json").read_text(encoding="utf-8"))
BASE_JUDGE_RULES = (CONFIG_DIR / "judge_rules.txt").read_text(encoding="utf-8")
RUBRICS = json.loads((CONFIG_DIR / "rubrics.json").read_text(encoding="utf-8"))

ALL_MODELS: Dict[str, str] = models_cfg["models"]
DEFAULT_RING: Dict[str, str] = models_cfg["ring_reviewers"]


# ------------------------------------------------------------------
# 2. Schemas & Scoring Tool
# ------------------------------------------------------------------
class Evaluation(TypedDict):
    reason: str             # Think & verify BEFORE assigning winner/scores
    winner_model: str
    correctness: int
    relevance: int
    clarity: int
    completeness: int
    overall_score: float
    verified_answer: str


class DebateState(TypedDict):
    query: str
    category: str
    rubric_prompt: str
    active_models: Dict[str, str]
    ring_reviewers: Dict[str, str]
    initial_answers: Dict[str, str]
    peer_reviews: Dict[str, str]     # key = target model being critiqued
    revised_answers: Dict[str, str]
    final_evaluation: Evaluation


def make_score_tool(category: str):
    weights = RUBRICS[category]["weights"]

    @tool(
        "calculate_overall_score",
        parse_docstring=True,
        description=(
            f"Calculates the weighted overall score for the {category} rubric. "
            "Each score (correctness, relevance, clarity, completeness) must be 0, 1, or 2."
        ),
    )
    def calculate_overall_score(
        correctness: int,
        relevance: int,
        clarity: int,
        completeness: int,
    ) -> float:
        """Calculate the weighted overall score.

        Args:
            correctness: Score for correctness (0, 1, or 2).
            relevance: Score for relevance (0, 1, or 2).
            clarity: Score for clarity (0, 1, or 2).
            completeness: Score for completeness (0, 1, or 2).

        Returns:
            The weighted overall score.
        """
        return round(
            correctness * weights["correctness"]
            + relevance * weights["relevance"]
            + clarity * weights["clarity"]
            + completeness * weights["completeness"],
            3,
        )

    return calculate_overall_score


# ------------------------------------------------------------------
# 3. Local Model Caller
# ------------------------------------------------------------------
def clip(text: str, limit: int = 1800) -> str:
    return text if len(text) <= limit else text[:limit] + "... [truncated]"


import re  # add at the top of the file

def call_local(model_tag: str, system: str, user: str, max_tokens: int = 220) -> str:
    t0 = time.perf_counter()
    if "qwen3" in model_tag:
        system += " /no_think"
    llm = ChatOllama(
        model=model_tag,
        temperature=0.2,
        num_ctx=8192,
        num_predict=max_tokens,
        keep_alive="5m",
        reasoning=False if "qwen3" in model_tag else None,
    )
    resp = llm.invoke([
        SystemMessage(content=system),
        HumanMessage(content=user),
    ])
    elapsed = time.perf_counter() - t0
    print(f"    done in {elapsed:.1f}s")
    return resp.content.strip()


# ------------------------------------------------------------------
# 4. LangGraph Nodes
# ------------------------------------------------------------------
def round_1_generate(state: DebateState) -> dict:
    print("Round 1: Independent generation...")
    sys_msg = (
        f"You are an expert in {state['category']}. "
        "Answer in 2-4 concise sentences. Be factually accurate."
    )
    initial = {}
    for name, tag in state["active_models"].items():
        print(f"  - {name} answering...")
        initial[name] = call_local(tag, sys_msg, state["query"], max_tokens=200)
    return {"initial_answers": initial}


def round_2_peer_review(state: DebateState) -> dict:
    print("Round 2: Distributed peer review...")
    sys_msg = (
        "You are a strict, concise peer reviewer. "
        "In 3 short bullet points, note any factual error, nuance, or gap."
    )
    active = state["active_models"]
    reviews = {}
    for reviewer, target in state["ring_reviewers"].items():
        if reviewer not in active or target not in active:
            continue
        print(f"  - {reviewer} reviewing {target}...")
        prompt = (
            f"Query:\n{state['query']}\n\n"
            f"Answer:\n{clip(state['initial_answers'][target])}\n\n"
            "Critique:"
        )
        reviews[target] = call_local(active[reviewer], sys_msg, prompt, max_tokens=160)
    return {"peer_reviews": reviews}


def round_3_revise(state: DebateState) -> dict:
    print("Round 3: Defence and revision...")
    sys_msg = (
        "Defend what is right, fix any valid flaw from the critique, "
        "and output a clean final answer in 2-4 sentences."
    )
    revised = {}
    for name, tag in state["active_models"].items():
        print(f"  - {name} revising...")
        critique = state["peer_reviews"].get(name, "No critique received.")
        prompt = (
            f"Query:\n{state['query']}\n\n"
            f"Your Answer:\n{clip(state['initial_answers'][name])}\n\n"
            f"Critique:\n{clip(critique)}\n\n"
            "Revised answer:"
        )
        revised[name] = call_local(tag, sys_msg, prompt, max_tokens=260)
    return {"revised_answers": revised}


def final_judge(state: DebateState) -> dict:
    print("Final Judge: Gemini evaluating the debate...")
    score_tool = make_score_tool(state["category"])
    judge = create_agent(
        model="google_genai:gemini-3.5-flash-lite",
        tools=[score_tool],
        response_format=Evaluation,
        system_prompt=state["rubric_prompt"],
    )

    parts = [f"Category: {state['category']}\nQuery:\n{state['query']}\n"]
    for name in state["active_models"]:
        parts.append(
            f"\n=== MODEL: {name} ===\n"
            f"[Initial]\n{state['initial_answers'].get(name, '')}\n"
            f"[Critique]\n{state['peer_reviews'].get(name, '')}\n"
            f"[Revised]\n{state['revised_answers'].get(name, '')}\n"
        )

    result = judge.invoke({
        "messages": [{"role": "user", "content": "\n".join(parts)}]
    })
    return {"final_evaluation": result["structured_response"]}


def build_graph():
    builder = StateGraph(DebateState)
    builder.add_node("round_1", round_1_generate)
    builder.add_node("round_2", round_2_peer_review)
    builder.add_node("round_3", round_3_revise)
    builder.add_node("judge", final_judge)

    builder.add_edge(START, "round_1")
    builder.add_edge("round_1", "round_2")
    builder.add_edge("round_2", "round_3")
    builder.add_edge("round_3", "judge")
    builder.add_edge("judge", END)
    return builder.compile()


debate_graph = build_graph()


# ------------------------------------------------------------------
# 5. Helpers for Gradio UI
# ------------------------------------------------------------------
def make_ring(selected_models: list[str]) -> str:
    """Auto-generate a clean peer-review ring JSON from selected models."""
    if len(selected_models) < 2:
        return "{}"
    ring = {
        selected_models[i]: selected_models[(i + 1) % len(selected_models)]
        for i in range(len(selected_models))
    }
    return json.dumps(ring, indent=2)


def save_transcript(result: dict) -> tuple[Path, Path]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    md_path = OUT_DIR / f"debate_{ts}.md"
    json_path = OUT_DIR / f"debate_{ts}.json"

    lines = [
        "# VeriLLM Debate Transcript",
        f"- **Timestamp:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"- **Category:** {result['category']}",
        f"- **Query:** {result['query']}",
        "",
        "---",
        "## Verified Jury Verdict",
    ]
    for k, v in result["final_evaluation"].items():
        lines.append(f"- **{k}:** {v}")

    lines.extend(["", "---", "## Full Debate Breakdown"])
    for name in result["active_models"]:
        lines.extend([
            f"\n### Model: `{name}`",
            "#### Round 1 — Initial Answer",
            result["initial_answers"].get(name, ""),
            "",
            "#### Round 2 — Peer Critique Received",
            result["peer_reviews"].get(name, ""),
            "",
            "#### Round 3 — Revised Answer",
            result["revised_answers"].get(name, ""),
        ])

    md_path.write_text("\n".join(lines), encoding="utf-8")
    json_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return md_path, json_path


def run_debate(
    query: str,
    category: str,
    selected_models: list[str],
    ring_json_str: str,
    progress=gr.Progress(track_tqdm=False),
):
    if not query.strip():
        yield "Please enter a question.", "", "", gr.update(value="Run Debate", interactive=True)
        return
    if len(selected_models) < 2:
        yield "Select at least 2 models for a debate.", "", "", gr.update(value="Run Debate", interactive=True)
        return

    try:
        ring = json.loads(ring_json_str)
    except json.JSONDecodeError as e:
        yield f"Invalid Peer-Reviewer JSON: {e}", "", "", gr.update(value="Run Debate", interactive=True)
        return

    active_models = {m: ALL_MODELS[m] for m in selected_models if m in ALL_MODELS}
    rubric_block = json.dumps(RUBRICS[category], indent=2)
    judge_sys_prompt = (
        f"{BASE_JUDGE_RULES}\n\n"
        f"Category Rubric ({category}):\n{rubric_block}\n\n"
        "You are the final jury judge after a multi-model debate. "
        "Compare each model's initial and revised answers, call calculate_overall_score "
        "for the winning revised answer, and return the best verified answer in `verified_answer`."
    )

    state = {
        "query": query.strip(),
        "category": category,
        "rubric_prompt": judge_sys_prompt,
        "active_models": active_models,
        "ring_reviewers": ring,
        "initial_answers": {},
        "peer_reviews": {},
        "revised_answers": {},
        "final_evaluation": {},
    }

    # Immediately lock button + show Round 1 status
    progress(0.1, desc="Round 1/4: Generating independent answers...")
    yield (
        "### Round 1/4: Models are thinking independently...",
        "_Waiting for Round 1 to finish..._",
        "",
        gr.update(value="Running Debate... (Round 1/4)", interactive=False),
    )

    step_meta = {
        "round_1": (0.35, "Round 2/4: Distributed peer review in progress...", "Running Debate... (Round 2/4)"),
        "round_2": (0.65, "Round 3/4: Models defending & revising answers...", "Running Debate... (Round 3/4)"),
        "round_3": (0.85, "Round 4/4: Gemini jury verifying & scoring...", "Judging... (Round 4/4)"),
    }

    for update in debate_graph.stream(state):
        node_name, node_out = next(iter(update.items()))
        state.update(node_out)

        # Build live partial transcript after every round
        transcript_lines = []
        for name in active_models:
            transcript_lines.append(
                f"### `{name}`\n"
                f"**Round 1 (Initial):** {state['initial_answers'].get(name, '_pending..._')}\n\n"
                f"**Round 2 (Critique Received):**\n{state['peer_reviews'].get(name, '_pending..._')}\n\n"
                f"**Round 3 (Revised):** {state['revised_answers'].get(name, '_pending..._')}\n\n---"
            )
        transcript_md = "\n".join(transcript_lines)

        if node_name in step_meta:
            pct, status_msg, btn_label = step_meta[node_name]
            progress(pct, desc=status_msg)
            yield (
                f"### {status_msg}",
                transcript_md,
                "",
                gr.update(value=btn_label, interactive=False),
            )

    progress(1.0, desc="Done!")
    ev = state["final_evaluation"]
    verdict_md = (
        f"### Winner: `{ev['winner_model']}` (Score: **{ev['overall_score']} / 2.0**)\n"
        f"**Verified Answer:**\n{ev['verified_answer']}\n\n"
        f"**Judge Reasoning:**\n{ev['reason']}\n\n"
        f"- Correctness: `{ev['correctness']}` | Relevance: `{ev['relevance']}` "
        f"| Clarity: `{ev['clarity']}` | Completeness: `{ev['completeness']}`"
    )

    md_path, json_path = save_transcript(state)
    save_status = f"Saved to:\n- `{md_path}`\n- `{json_path}`"

    yield (
        verdict_md,
        transcript_md,
        save_status,
        gr.update(value="Run Debate", interactive=True),
    )


# ------------------------------------------------------------------
# 6. Gradio Layout
# ------------------------------------------------------------------
with gr.Blocks(title="VeriLLM — Multi-Model Debate Jury") as demo:
    gr.Markdown("# VeriLLM — Local Multi-Model Debate & Jury")

    with gr.Row():
        with gr.Column(scale=2):
            query_box = gr.Textbox(
                label="Ask a Question",
                lines=3,
                placeholder="A bat and a ball cost ₹110 in total...",
            )
            category_dd = gr.Dropdown(
                choices=list(RUBRICS.keys()),
                value="Mathematics" if "Mathematics" in RUBRICS else list(RUBRICS.keys())[0],
                label="Rubric Category",
            )
            model_checks = gr.CheckboxGroup(
                choices=list(ALL_MODELS.keys()),
                value=list(ALL_MODELS.keys()),
                label="Select Participating Models",
            )
        with gr.Column(scale=1):
            ring_box = gr.Code(
                value=json.dumps(DEFAULT_RING, indent=2),
                language="json",
                label="Peer-Reviewer Ring (reviewer -> target)",
            )
            auto_ring_btn = gr.Button("Auto-Build Ring from Selected Models")

    run_btn = gr.Button("Run Debate", variant="primary")

    verdict_out = gr.Markdown(label="Verified Jury Verdict")
    with gr.Accordion("Full Debate Breakdown", open=True):
        transcript_out = gr.Markdown()
    save_status_out = gr.Markdown()

    auto_ring_btn.click(make_ring, inputs=model_checks, outputs=ring_box)
    run_btn.click(
        run_debate,
        inputs=[query_box, category_dd, model_checks, ring_box],
        outputs=[verdict_out, transcript_out, save_status_out, run_btn],
    )

if __name__ == "__main__":
    demo.launch()
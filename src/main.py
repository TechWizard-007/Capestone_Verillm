import base64
import shutil
import subprocess
import tempfile
from pathlib import Path

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from langchain_ollama import ChatOllama
from langgraph.graph import END, START, StateGraph
from typing_extensions import TypedDict

ROOT_DIR = Path(__file__).resolve().parent.parent
EXAMPLES_DIR = ROOT_DIR / "examples"

load_dotenv(ROOT_DIR / ".env")


class Evaluation(TypedDict):
    correctness: int
    relevance: int
    clarity: int
    completeness: int
    overall_score: float
    reason: str


class VideoState(TypedDict):
    video_path: str
    question: str
    answer: str


@tool(
    "Gk_Overall_Score_Tool",
    parse_docstring=True,
    description=(
        "Calculates the weighted overall score for the General Knowledge rubric. "
        "It takes the four criterion scores: correctness, relevance, clarity, "
        "and completeness. Each score must be either 0, 1, or 2."
    ),
)
def overall_score_tool(
    correctness: int,
    relevance: int,
    clarity: int,
    completeness: int,
) -> float:
    """Calculate the weighted overall score for the General Knowledge rubric.

    Args:
        correctness: Score for correctness. Must be 0, 1, or 2.
        relevance: Score for relevance. Must be 0, 1, or 2.
        clarity: Score for clarity. Must be 0, 1, or 2.
        completeness: Score for completeness. Must be 0, 1, or 2.

    Returns:
        The weighted overall score.
    """
    return (
        correctness * 0.50
        + relevance * 0.20
        + clarity * 0.15
        + completeness * 0.15
    )


def run_text_evaluation(query: str) -> None:
    candidate_agent = create_agent(
        model=ChatOllama(model="llama3.1:latest"),
        system_prompt="You're a research agent. Answer accurately and clearly.",
    )
    candidate_resp = candidate_agent.invoke(
        {"messages": [{"role": "user", "content": query}]}
    )
    candidate_answer = candidate_resp["messages"][-1].content

    print("\n--- Candidate Response (llama3.1) ---")
    print(candidate_answer)

    sys_prompt = (EXAMPLES_DIR / "sysPrompt.txt").read_text(encoding="utf-8")
    evaluator_agent = create_agent(
        model="google_genai:gemini-3.1-flash-lite",
        tools=[overall_score_tool],
        response_format=Evaluation,
        system_prompt=sys_prompt,
    )

    conversation = f"Query:\n{query}\n\nCandidate Response:\n{candidate_answer}"
    eval_resp = evaluator_agent.invoke(
        {"messages": [{"role": "user", "content": conversation}]}
    )
    evaluation = eval_resp["structured_response"]

    print("\n--- Evaluation ---")
    for criteria, value in evaluation.items():
        print(f"{criteria}: {value}")

    (EXAMPLES_DIR / "response.txt").write_text(str(evaluation), encoding="utf-8")
    print(f"\nSaved evaluation to {EXAMPLES_DIR / 'response.txt'}")


def get_video_duration(video_path: str) -> float:
    out = subprocess.check_output([
        "ffprobe",
        "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        video_path,
    ])
    return float(out.strip())


def extract_frames_ffmpeg(video_path: str, max_frames: int = 16) -> list[tuple[str, str]]:
    duration = get_video_duration(video_path)
    interval_sec = max(1.0, duration / max_frames)

    temp_dir = Path(tempfile.mkdtemp(prefix="qwen_frames_"))
    try:
        output_pattern = str(temp_dir / "frame_%04d.jpg")
        subprocess.run(
            [
                "ffmpeg",
                "-i", video_path,
                "-vf", f"fps=1/{interval_sec:.3f},scale=448:-1",
                "-frames:v", str(max_frames),
                "-q:v", "3",
                output_pattern,
                "-hide_banner",
                "-loglevel", "error",
            ],
            check=True,
        )

        frames_with_ts = []
        for idx, frame_file in enumerate(sorted(temp_dir.glob("frame_*.jpg"))):
            total_sec = int(idx * interval_sec)
            mins, secs = divmod(total_sec, 60)
            timestamp = f"{mins:02d}:{secs:02d}"
            b64 = base64.b64encode(frame_file.read_bytes()).decode("utf-8")
            frames_with_ts.append((timestamp, b64))
        return frames_with_ts
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


def analyze_video_node(state: VideoState) -> dict:
    frames = extract_frames_ffmpeg(state["video_path"], max_frames=16)

    content = [
        {
            "type": "text",
            "text": (
                "You are analyzing sequential frames from a video. "
                "Use the provided timestamps to track motion and events.\n"
                f"User Request: {state['question']}"
            ),
        }
    ]
    for ts, b64 in frames:
        content.append({"type": "text", "text": f"[Timestamp {ts}]"})
        content.append({
            "type": "image_url",
            "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
        })

    llm = ChatOllama(
        model="qwen3-vl:8b-instruct",
        num_ctx=24576,
        temperature=0.2,
    )
    response = llm.invoke([HumanMessage(content=content)])
    return {"answer": response.content}


def build_video_graph():
    builder = StateGraph(VideoState)
    builder.add_node("analyze_video", analyze_video_node)
    builder.add_edge(START, "analyze_video")
    builder.add_edge("analyze_video", END)
    return builder.compile()


def run_video_analysis(video_path: str, question: str) -> None:
    graph = build_video_graph()
    result = graph.invoke({
        "video_path": video_path,
        "question": question,
        "answer": "",
    })
    print("\n--- Video Analysis ---")
    print(result["answer"])


def main() -> None:
    print("VeriLLM")
    print("1. Text Query + Rubric Evaluation")
    print("2. Video Analysis (Qwen3-VL + ffmpeg)")
    choice = input("Choose mode (1 or 2): ").strip()

    if choice == "1":
        query = input("Enter your query: ").strip()
        if query:
            run_text_evaluation(query)
    elif choice == "2":
        default_video = str(EXAMPLES_DIR / "The_Daily_Dweebs.webm")
        video_path = input(f"Video path [{default_video}]: ").strip() or default_video
        question = (
            input("Question [Summarize everything happening in this clip with exact timestamps.]: ").strip()
            or "Summarize everything happening in this clip with exact timestamps."
        )
        run_video_analysis(video_path, question)
    else:
        print("Invalid choice. Please enter 1 or 2.")


if __name__ == "__main__":
    main()
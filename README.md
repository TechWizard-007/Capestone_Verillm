# VeriLLM

> *"Making AIs compete, critique, and collaborate before they dare answer you."*

Letting a single LLM answer a high-stakes question unchecked is like letting a witness cross-examine themselves—fast, confident, and occasionally a work of pure fiction.

**VeriLLM** (`capestone-verillm`) is a multi-LLM evaluation and multimodal verification engine built with **LangChain**, **LangGraph**, and **`uv`**. Inspired by multi-agent debate research ([Du et al., 2023](https://arxiv.org/abs/2305.14325)), it pairs local and cloud models with a **rubric-driven judge**, **deterministic tool-based scoring**, and a **memory-conscious video analysis pipeline**—moving AI responses from *"trust me, bro"* to auditable, scored reasoning.

---

## Why This Architecture Stands Out

Beyond wrapping an API call, VeriLLM demonstrates several production-minded engineering choices:

* **Hybrid Local + Cloud Orchestration:** Combines local inference via **Ollama** (`llama3.1`, `llama3`, `gemma3`, `qwen3-vl`) with cloud reasoning via **Gemini** (`gemini-3.1-flash-lite`)—keeping experimentation cheap, flexible, and privacy-friendly (`langchain-openai` and `langchain-xai` are also wired in dependencies for multi-provider expansion).
* **Deterministic Math Over LLM Vibes:** Instead of asking an LLM to eyeball a final grade or do weighted arithmetic in its head, the evaluator is bound to `Gk_Overall_Score_Tool`, guaranteeing exact rubric math every single time.
* **Strict Typed Outputs (`TypedDict`):** Enforces a structured `Evaluation` schema (`correctness`, `relevance`, `clarity`, `completeness`, `overall_score`, `reason`) so downstream systems get predictable data, not walls of prose.
* **Lightweight Multimodal State Design:** The LangGraph video pipeline (`VideoState`) keeps heavy base64 image payloads **out** of graph state, dynamically caps extraction at 16 evenly spaced frames (`448px` width via `ffmpeg`/`ffprobe`) with timestamp tags, and auto-cleans temporary directories after inference.

---

## What's Currently Built (`src/main.py`)

Running `src/main.py` gives you two interactive modes built directly from the research notebooks:

1. **Mode 1 — Text Query + Rubric Evaluation**
   * Generates a candidate response using a local `ChatOllama` (`llama3.1:latest`) research agent.
   * Evaluates the response using `gemini-3.1-flash-lite` against the **General Knowledge Rubric** (`examples/sysPrompt.txt`).
   * Calls `Gk_Overall_Score_Tool` to compute the weighted score, prints the structured verdict, and saves the result to `examples/response.txt`.

2. **Mode 2 — Multimodal Video Analysis (`LangGraph` + `Qwen3-VL`)**
   * Probes video duration with `ffprobe` and extracts up to 16 evenly spaced, timestamped frames with `ffmpeg`.
   * Feeds the frame sequence into a `LangGraph` `StateGraph` powered by local `qwen3-vl:8b-instruct` (`num_ctx=24576`) to produce a timestamped breakdown of events.

---

## Architecture Diagrams

### 1. Current Architecture (Unified CLI + R&D Pipelines)

> *Now upgraded from "scattered `.txt` handoffs" to a single runnable entrypoint—no duct tape required.*

```mermaid
flowchart TD
    CLI["src/main.py<br/>(Interactive Entry Point)"] --> MODE{"Select Mode"}

    subgraph M1["Mode 1: Candidate Generation & Rubric Judge"]
        MODE -->|"1. Text Query"| CAND["Candidate Agent<br/>(ChatOllama: llama3.1:latest)"]
        CAND -->|"Query + Candidate Answer"| EVAL["Evaluator Agent<br/>(gemini-3.1-flash-lite)"]
        RUBRIC["examples/sysPrompt.txt<br/>(General Knowledge Rubric)"] --> EVAL
        EVAL <-->|"Tool Call"| TOOL["Gk_Overall_Score_Tool<br/>(50% C · 20% R · 15% Cl · 15% Co)"]
        EVAL --> OUT1["Structured Evaluation<br/>(TypedDict -> examples/response.txt)"]
    end

    subgraph M2["Mode 2: Multimodal Video Graph (LangGraph)"]
        MODE -->|"2. Video + Question"| FFMPEG["ffprobe + ffmpeg<br/>(Up to 16 Timestamped Frames, 448px)"]
        FFMPEG --> LG["LangGraph StateGraph<br/>(analyze_video_node)"]
        LG --> VLM["ChatOllama<br/>(qwen3-vl:8b-instruct)"]
        VLM --> OUT2["Timestamped Video Analysis"]
    end
```

### 2. Future Architecture (Multi-Round Multimodal Debate + ChromaDB)

> *Because two AIs arguing under a strict rubric—backed by actual retrieved facts—beat one AI guessing in a vacuum.*

```mermaid
flowchart LR
    IN["Multimodal Input<br/>(Text, Documents, Video Clips)"] --> ROUTER{"Input Processor"}
    ROUTER -->|"Video / Images"| VIS["ffmpeg Frame Sampler<br/>+ Vision-Language Agent (Qwen3-VL)"]
    ROUTER -->|"Text / Docs"| RAG["Context Retriever"]
    VIS --> RAG

    CHROMA[("ChromaDB<br/>Vector Store<br/>(Domain Docs / Precedents / Memory)")] <-->|"Retrieve Grounding Context"| RAG

    RAG --> DEBATE

    subgraph DEBATE["LangGraph Multi-Round Multimodal Debate Loop"]
        direction TB
        A1["Candidate Agent A<br/>(Cloud / Gemini)"] <-->|"Compete & Critique"| A2["Candidate Agent B<br/>(Local / Ollama)"]
        A2 <-->|"Compete & Critique"| A3["Candidate Agent C<br/>(xAI / OpenAI)"]
        A3 <-->|"Refine Across Rounds"| A1
    end

    DEBATE --> JUDGE["Rubric Evaluator Agent<br/>+ Deterministic Scoring Tools"]
    JUDGE -->|"Score < Threshold<br/>(Send Back for Another Round)"| DEBATE
    JUDGE -->|"Verified & Scored"| FINAL["Final Audited Output<br/>+ Confidence Breakdown"]
```

---

## Evaluation Rubric (`examples/sysPrompt.txt`)

Every criterion is scored on a `0–2` scale (`0` = Does not satisfy, `1` = Partially satisfies, `2` = Fully satisfies):

| Criterion | Weight | What the Judge Checks |
| :--- | :---: | :--- |
| **Correctness** | **50%** | Factual accuracy and absence of hallucinations or errors |
| **Relevance** | **20%** | Directly answers the prompt without fluff or tangents |
| **Completeness** | **15%** | Covers all essential details needed for an adequate answer |
| **Clarity** | **15%** | Organization, readability, and ease of interpretation |

---

## Project Structure

```text
capestone-verillm/
├── .env                         # Local API keys (git-ignored)
├── .gitignore
├── .python-version              # Python 3.12+
├── pyproject.toml               # Project metadata & dependencies
├── uv.lock                      # Reproducible dependency lockfile
├── README.md
├── src/
│   ├── main.py                  # Unified CLI entry point (Text Evaluation + Video Graph)
│   ├── queryInput.py            # Standalone CLI query logger helper
│   └── Exp3_fileSystems.py      # File reading experiment helper
├── notebooks/
│   ├── exp1.ipynb               # Multi-model agent experiments (Gemini, Llama 3.1/3, Gemma 3)
│   ├── Evaluator1.ipynb         # Initial structured evaluation prototype
│   ├── Evaluator1_Experiment.ipynb # Tool-assisted rubric scoring experiments
│   └── VisualInputExperiment.ipynb # LangGraph + ffmpeg + Qwen3-VL video pipeline
└── examples/
    ├── sysPrompt.txt            # General Knowledge evaluator rubric & instructions
    ├── RecordedConversation.txt
    ├── testingRecordedConversation.txt
    ├── response.txt             # Sample structured evaluation output
    ├── TableData.csv            # Experiment logging table
    └── The_Daily_Dweebs.webm    # Sample clip for multimodal video testing
```

---

## Getting Started

### Prerequisites
* **Python 3.12+** & [`uv`](https://docs.astral.sh/uv/)
* **Ollama** installed and running locally
* **`ffmpeg` & `ffprobe`** installed and available on your system `PATH` (for Mode 2 video analysis)

### 1. Install Dependencies

```bash
git clone https://github.com/TechWizard-007/Capestone_Verillm.git
cd capestone-verillm
uv sync
```

### 2. Configure Environment Variables

Create a `.env` file in the root directory (keeping it safely out of Git commits):

```env
GEMINI_API_KEY="your_gemini_api_key_here"
XAI_API_KEY="your_xai_api_key_here"       # Optional
OPENAI_API_KEY="your_openai_api_key_here" # Optional
```

### 3. Pull Local Ollama Models

```bash
ollama pull llama3.1:latest
ollama pull qwen3-vl:8b-instruct
# Optional models explored in notebooks/exp1.ipynb:
ollama pull llama3:latest
ollama pull gemma3:latest
```

### 4. Run VeriLLM

```bash
uv run python src/main.py
```

Choose **Mode 1** to test local candidate generation + Gemini rubric scoring, or **Mode 2** to run the LangGraph multimodal video pipeline (defaults to `examples/The_Daily_Dweebs.webm`).

---

## Roadmap

- [ ] **Multi-Round Multimodal Debate Loop:** Connect multiple candidate agents and an adversarial critic in a cyclic `LangGraph` workflow (extending [Du et al., 2023](https://arxiv.org/abs/2305.14325))
- [ ] **ChromaDB Integration:** Add vector storage and retrieval for grounded RAG context, domain knowledge, and past evaluation memory
- [ ] **Domain-Specific Rubrics:** Expand beyond General Knowledge into specialized high-stakes workflows (such as legal document/case triage)
- [ ] **Automated Benchmark Suite:** Compare single-LLM baselines against multi-round VeriLLM verification across standardized test sets

---

## References

* Du, Y., Li, S., Torralba, A., Tenenbaum, J. B., & Mordatch, I. (2023). *Improving Factuality and Reasoning in Language Models through Multiagent Debate*. [arXiv:2305.14325](https://arxiv.org/abs/2305.14325)

# Agentic Profile Matching

A conversational, LangGraph-based recruiting agent that screens and ranks resumes against job descriptions — extending a Milestone 2 RAG pipeline (semantic + hybrid search) into a stateful, multi-turn agent capable of iterative refinement, candidate comparison, interview question generation, and multi-round hire/no-hire screening.

## Project Structure

```
Agentic_Profile_Matching/
├── file_assistant/            # Milestone 1 tools (read/list/write/search files)
│   ├── __init__.py
│   ├── fs_tool.py
│   └── llm_file_assistant.py
├── rag_engine/                 # Milestone 2 RAG pipeline, reused as the agent's search tool
│   ├── __init__.py
│   ├── resume_rag.py
│   └── job_matcher.py
├── resumes/                    # Synthetic resume dataset (31 files)
├── job_descriptions/           # Synthetic job descriptions (6 files)
├── chroma_db/                  # Persisted vector store (generated locally, git-ignored)
├── matching_agent.py            # The LangGraph agent — state, nodes, edges, CLI loop
├── docs/
│   ├── state_machine_diagram.md   # Mermaid diagram of the full graph
│   └── test_scenarios.md          # 6 documented conversation flows + known edge cases
├── tests/                         # Offline unit tests (mocked LLM)
├── ISSUES.md                      # Known, not-yet-fixed bugs
└── requirements.txt
```

## Setup

```bash
pip3 install -r requirements.txt
export OPENROUTER_API_KEY="your-key-here"
export COHERE_API_KEY="your-key-here"
```

On a fresh clone, build the vector store once (`chroma_db/` is git-ignored). It is safe to re-run after editing resumes:

```bash
python3 -m rag_engine.resume_rag --ingest
```

## Usage

Run the agent from the project root:

```bash
python3 -m matching_agent
```

The agent runs an initial screening pass on `job_descriptions/jd_01.txt` by default, then drops into an interactive loop:

```
Your turn (or type 'done' to finish): compare the top 3
Your turn (or type 'done' to finish): why did Marcus rank higher than Mateo?
Your turn (or type 'done' to finish): give me interview questions for Rajesh
Your turn (or type 'done' to finish): actually I only need 3+ years experience
Your turn (or type 'done' to finish): done
```

## Architecture

Built with [LangGraph](https://github.com/langchain-ai/langgraph), which models the agent as a graph of:
- **State** — a shared dict-like object (`AgentState`) carrying conversation history, parsed job requirements, and the current candidate shortlist across every step
- **Nodes** — plain Python functions that read and update that state
- **Edges** — fixed or *conditional* transitions between nodes; conditional edges let the agent branch or loop based on what's in the state (e.g. what the user just asked)

### Workflow

```
START → parse_jd → extract_requirements → search_resumes → generate_report → final_recommendation → human_feedback
                                                                                                              │
                        ┌─────────────────────────────────────────────────────────────────────────────────────┤
                        ▼                    ▼                    ▼                       ▼                   ▼
                extract_requirements    search_resumes         compare            interview_questions        END
                (requirements changed)  (fresh search)     (side-by-side)          (screening Qs)      (conversation over)
                        │                    │                    │                       │
                        └────────────────────┴────────────────────┴───────────────────────┘
                                                              │
                                                        human_feedback (loop back)
```

See [`docs/state_machine_diagram.md`](docs/state_machine_diagram.md) for the full Mermaid diagram (renders natively on GitHub).

## Nodes

| Node | Purpose |
|---|---|
| `parse_jd` | Loads job description text (from a file path or pasted text) |
| `extract_requirements` | LLM call — splits requirements into must-have vs nice-to-have skills, plus minimum years. Also handles **refinement**: on later turns, updates only the fields the user is asking to change, preserving the rest |
| `search_resumes` | Wraps Milestone 2's `match_resumes_to_job()` — semantic + hybrid search, experience filtering, hybrid scoring |
| `generate_report` | LLM call per candidate — strengths, gaps vs. requirements, and improvement suggestions for borderline candidates |
| `final_recommendation` | Round 3 of screening — LLM call per top-5 candidate producing a hire / no-hire / hire-with-reservations verdict, a confidence level, and a justification |
| `human_feedback` | The conversational hub. Takes the next user message, classifies its intent via an LLM call, and routes to the matching node |
| `compare_candidates` | Head-to-head comparison of named or top-N candidates, reusing their existing reports |
| `generate_interview_questions` | 5 tailored screening questions for a named candidate, targeting their specific gaps |
| `explain_ranking` | Answers free-form questions about *why* candidates ranked the way they did |

## Multi-Round Screening

The agent implements a three-round funnel, demonstrated at the scale of this project's dataset (31 resumes rather than the brief's illustrative 100):

1. **Round 1 — Initial screen:** `search_resumes` narrows the full resume pool down to the top 10 via semantic + hybrid scoring
2. **Round 2 — Deep analysis:** `generate_report` produces a detailed strengths/gaps report for each of the 10
3. **Round 3 — Final recommendation:** `final_recommendation` issues a definitive hire/no-hire verdict with confidence and justification for the top 5

## Conversational Features

- **Natural language queries** — the agent classifies free-form input (e.g. *"compare the top 3"*, *"why did John rank higher than Jane?"*) into one of six intents and routes accordingly
- **Iterative refinement** — the user can change requirements mid-conversation (e.g. *"actually I only need 3+ years, not 5+"*); the agent updates only the mentioned fields, re-runs search and reporting. The refined requirements currently shape the reports and verdicts but not the search filter or scores (see `ISSUES.md`)
- **Explainability** — every candidate carries a full report and reasoning trail in state, so comparisons and "why" questions are answered from existing context rather than guessed


## Known Issues Found & Fixed

Building this surfaced several real, non-obvious LLM output failures — documented here rather than hidden, since diagnosing and handling them was a significant part of the actual engineering work:

- **Moderation-tag leakage:** `openrouter/free` occasionally returns `"User Safety: safe"` instead of the requested content. Fixed with a length/content sanity check and a single retry in `generate_report` and `final_recommendation`.
- **Markdown-fenced JSON:** despite explicit "return ONLY the JSON" instructions, the LLM sometimes wraps structured output in ` ```json ... ``` ` fences, breaking `json.loads()`. Fixed with a `strip_json_fence()` helper applied before every JSON parse.
- **Silent field-dropping on refinement:** when asked to update only one field (e.g. years of experience), the LLM would sometimes rewrite the entire requirements object and drop unrelated fields (e.g. empty out `must_have_skills`) instead of preserving them. Fixed with explicit "preserve untouched fields" prompt wording plus a code-level safety net that restores the previous value if a field is unexpectedly emptied.
- **Rate limiting on `openrouter/free`:** this agent makes substantially more LLM calls per run than the Milestone 2 pipeline (one call per candidate per node, per turn). Free-tier quota exhaustion was hit multiple times during development; testing was paced around daily quota resets.

## Limitations

- Demonstrated at the scale of 31 synthetic resumes rather than the 100+ implied by the brief's illustrative numbers; the funnel structure (screen → analyze → recommend) is scale-independent, but absolute timing/throughput at 100+ resumes is untested
- Intent classification in `human_feedback` relies on a single LLM call per turn with a fixed label set; ambiguous or compound requests (e.g. "compare top 3 and then give me interview questions for the winner") are not decomposed into multiple actions
- No persistent memory across separate program runs — conversation state exists only within a single `python3 -m matching_agent` session

## Tech Stack

- **Agent framework:** LangGraph
- **LLM:** OpenRouter (`openrouter/free`)
- **Embeddings:** Cohere `embed-english-v3.0`
- **Vector DB:** ChromaDB (persistent, local)
- **Language:** Python 3
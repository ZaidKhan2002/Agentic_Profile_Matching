# CLAUDE.md

Guidance for Claude Code when working in this repository. See `Readme.md` for the user-facing overview.

## What this is

A LangGraph recruiting agent that ranks resumes against a job description, then enters a multi-turn CLI loop (compare, explain, interview questions, refine requirements). Built in three milestones, each layered on the previous. Unfixed behavioural bugs are tracked in `ISSUES.md`.

1. `file_assistant/`: file tools (`fs_tool.py`: `read_file`, `list_files`, `write_file`, `search_in_file`) plus a standalone OpenRouter tool-calling demo (`llm_file_assistant.py`).
2. `rag_engine/`: Cohere embeddings + ChromaDB. `resume_rag.py` ingests resumes; `job_matcher.py` holds `match_resumes_to_job()`, the hybrid search.
3. `matching_agent.py`: the LangGraph `StateGraph`, its nodes, and the CLI entry point.

## Commands

All commands must run from the repo root: imports are package-relative and ChromaDB uses the relative path `chroma_db`.

```bash
pip3 install -r requirements.txt
export OPENROUTER_API_KEY=...  COHERE_API_KEY=...

python3 -m matching_agent          # run the agent (interactive; type 'done' to exit)
python3 -m rag_engine.job_matcher  # run Milestone 2 matching alone on jd_01, print JSON
python3 -m rag_engine.resume_rag   # print ChromaDB item count (ingest lines are commented out)
```

There are no automated tests, linter or build. `test_scenarios.md` records manual conversation runs. Every run makes live, paid or rate-limited API calls (OpenRouter `openrouter/free`, Cohere `embed-english-v3.0`).

## Agent flow (`matching_agent.py`)

`AgentState` (TypedDict): `conversation_history`, `job_description`, `requirements`, `candidate_shortlist`, `last_user_message`, `next_action`. Nodes return partial dicts that LangGraph merges into the state.

```
START → parse_jd → extract_requirements → search_resumes → generate_report → final_recommendation → human_feedback
human_feedback --(LLM-classified next_action)--> extract_requirements | search_resumes | compare | interview_questions | explain | END
compare / interview_questions / explain → human_feedback
```

- The initial `last_user_message` is hard-coded to `job_descriptions/jd_01.txt`. `parse_jd` reads it as a file if it ends in `.txt` and exists; otherwise it treats the message as JD text.
- `human_feedback` calls `input()` directly. An unrecognized intent label falls back to `explain`.
- `recursion_limit` is 50, which caps how many turns a session can last.
- The shortlist has top 10 candidates. `final_recommendation` adds `final_verdict` to only the top 5.
- Candidates are picked out of user messages by matching their **first name** as a substring (`compare`, `interview_questions`).

## Scoring (`rag_engine/job_matcher.py`)

The JD is embedded and the 40 nearest chunks are fetched. Chunks are grouped per resume, keeping the best distance for each. Resumes below the minimum years are filtered out. Score = `0.6 * semantic + 0.4 * keyword` with `semantic = (1 - cosine_distance/2) * 100` and `keyword = % of must-have skills found as substrings in the resume's SKILLS text`. Results are sorted descending and the top `top_k` are returned.

## Data formats (parsers depend on these exactly)

- **Resumes** (`resumes/*.txt`): section headers on their own lines, exactly `NAME`, `CONTACT`, `SUMMARY`, `SKILLS`, `EXPERIENCE`, `EDUCATION`. Years of experience come from the first `N years` regex match in SUMMARY (0 if none, e.g. fresh graduates).
- **JDs** (`job_descriptions/*.txt`): `KEY: value` lines with `TITLE`, `COMPANY`, `REQUIRED_SKILLS` (comma-separated), `EXPERIENCE_REQUIRED`, `RESPONSIBILITIES`, `QUALIFICATIONS`. Minimum years come from the first `N+ years` match anywhere in the JD.
- ChromaDB collection `resumes`: one document per resume section. ID is `"{filepath}::{SECTION}"`. Metadata: `filepath, section, name, skills, years_experience, education`.

## Gotchas and known discrepancies

- **Refined requirements do not reach the search.** `search_resumes` writes the raw JD text to `temp_jd.txt` (git-ignored, overwritten on every run) and calls `match_resumes_to_job`, which re-derives must-have skills and minimum years from the JD text with regex. Changes in `state["requirements"]` (for example "only need 3+ years") affect only the LLM prompts in `generate_report`, `final_recommendation` and `interview_questions`, not filtering or scoring. Fixing this means passing the requirements into the matcher.
- The `research` intent re-runs the same search on the same JD; no new input feeds it.
- In `final_recommendation`, the retry `call_llm` sits outside its `if`, so every candidate gets two LLM calls. `generate_report` has the correct pattern.
- `strip_json_fence()` must be applied before every `json.loads` on LLM output. The model also sometimes returns `"User Safety: safe"` instead of content; that is why the sanity check and retry exist.
- `extract_requirements` has a safety net that restores skill lists the LLM empties during refinement. Keep it if you change that prompt.
- The Cohere client and ChromaDB collection are created lazily by `_get_cohere()` / `_get_collection()` in each `rag_engine` module, and the OpenRouter client by `_get_client()` in `llm_file_assistant.py`, whose demo `run_query` now runs only under `__main__`. Do not reintroduce module-level clients or calls: importing must stay free of side effects.
- Re-running ingestion (`store_resumes_in_chromadb`) uses `collection.add` with fixed IDs, so it will conflict or duplicate. Clear or `upsert` first.
- The docs are out of date with the code: Readme says `fs_tools.py` (the actual file is `fs_tool.py`) and calls `chroma_db/` "not committed" without saying it is now git-ignored and must be built locally. `state_machine_diagram.md` leaves out the `final_recommendation` node.
- LLM model is `openrouter/free` everywhere. The free tier rate-limits quickly because each turn makes about one call per candidate per node.

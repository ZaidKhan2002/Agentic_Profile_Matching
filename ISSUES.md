# Known Issues

Behavioural bugs that are known but deliberately not fixed yet. Each entry says where the problem is and what a fix would involve.

## Refined requirements do not reach the search

`search_resumes` (`matching_agent.py`) writes the raw JD text to `temp_jd.txt` and calls `match_resumes_to_job`, which re-derives must-have skills and minimum years from that text with regex. Edits to `state["requirements"]` (e.g. "I only need 3+ years") change only the LLM prompts in `generate_report`, `final_recommendation` and `interview_questions`. They do not change filtering or scoring, so the shortlist does not change after a refinement.

**Fix:** let `match_resumes_to_job` accept `must_have_skills` and `min_years` directly, and pass them in from `state["requirements"]`.

## `research` intent repeats the same search

Routing to `search_resumes` from `human_feedback` re-runs the identical query on the identical JD; no new input feeds it.

**Fix:** depends on the item above; once requirements drive the search, a re-search becomes meaningful.

## Candidate lookup by first-name substring

`compare_candidates` and `generate_interview_questions` find candidates by checking whether their first name appears anywhere in the user's message. Short names can match inside other words, and two candidates with the same first name cannot be told apart.

**Fix:** match on whole words, and fall back to full name or rank number when a name is ambiguous.

## Session length capped by `recursion_limit`

`recursion_limit=50` counts every node visit, so a long conversation ends with a `GraphRecursionError` instead of a clean exit.

**Fix:** catch the error and end the session gracefully, or raise the limit.

## Free-tier rate limiting

Every node makes about one LLM call per candidate on each turn. The `openrouter/free` tier runs out quickly.

**Fix:** batch candidates into a single prompt, or make the model configurable.

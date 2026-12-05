# Known Issues

Behavioural bugs that are known but deliberately not fixed yet. Each entry says where the problem is and what a fix would involve. **Not all issues are fixed:** the entries below are still open; fixed ones are listed under [Resolved](#resolved).

## `research` intent repeats the same search

Routing to `search_resumes` from `human_feedback` re-runs the search with the current JD and requirements. Requirements now drive the search, but a refinement already re-runs it (`extract_requirements → search_resumes`), so `research` on its own gets no new input and returns the same shortlist.

**Fix:** give `research` something new to search with, e.g. extra terms from the user's message, a broader `top_k`, or relaxed requirements.

## Candidate lookup by first-name substring

`compare_candidates` and `generate_interview_questions` find candidates by checking whether their first name appears anywhere in the user's message. Short names can match inside other words, and two candidates with the same first name cannot be told apart.

**Fix:** match on whole words, and fall back to full name or rank number when a name is ambiguous.

## Free-tier rate limiting

Every node makes about one LLM call per candidate on each turn, and the model is fixed to `openrouter/free`, which runs out quickly. `call_llm` now retries rate limits (429) with backoff and the nodes degrade instead of crashing, which softens this but does not reduce the number of calls.

**Fix:** batch candidates into a single prompt, or make the model configurable.

## Keyword score can be stuffed

`keyword_score` (`rag_engine/job_matcher.py`) checks whether each must-have skill appears as a substring of the resume's SKILLS text. A resume that simply lists every required skill gets a keyword score of 100 with no supporting experience. Repetition cannot push it above 100 (tested), but listing is enough.

**Fix:** give less weight to skills that are listed but never appear in EXPERIENCE, or score skills from the experience text.

## Zero-width characters can hide a data-block tag

`wrap_untrusted` NFKC-normalises text and escapes tags such as `</resume>`, but NFKC keeps zero-width characters, so a tag like `</re​sume>` is not escaped. Whether a model reads it as a closing tag is untested.

**Fix:** strip Unicode format characters (category `Cf`) before escaping tags.

## `run_query` has no retry or timeout

`file_assistant/llm_file_assistant.run_query` calls the OpenAI client directly, so a rate limit or API error still raises, and its client has no timeout. Tool-call errors are handled; API errors are not.

**Fix:** route its calls through a retrying helper like `call_llm` (which would need to accept `tools`), and set a timeout on its client.

## Resolved

- **Refined requirements do not reach the search.** Fixed in `42a1d3d`: `search_resumes` converts `state["requirements"]` to a `Requirements` model and passes it to `match()`, so refinements change filtering and scoring. Covered by `tests/test_requirements.py`.
- **Session length capped by `recursion_limit`.** Fixed in `e8026cd`: `run_cli()` catches `GraphRecursionError` (and any unexpected error), prints a message and resumes at `human_feedback`, so the session continues. Covered by `tests/test_cli_session.py`.

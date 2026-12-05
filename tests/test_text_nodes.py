"""call_llm_text and the four free-text nodes. call_llm and time.sleep are patched; no network."""
import pytest

import matching_agent
from matching_agent import LLMError, call_llm_text

GOOD = "Jane has five years of Python and SQL and deployed services on AWS; Kubernetes is her gap."
BAD_REPLIES = ["Response: User Safety: safe", "", "ok", None]
INVALID = "unavailable: the model returned an invalid answer"
UNREACHABLE = "unavailable: the model could not be reached"


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(matching_agent.time, "sleep", lambda s: None)


@pytest.fixture
def llm(monkeypatch):
    prompts = []

    def install(*script):
        queue = list(script)

        def fake(prompt):
            prompts.append(prompt)
            item = queue.pop(0)
            if isinstance(item, BaseException):
                raise item
            return item
        monkeypatch.setattr(matching_agent, "call_llm", fake)
        return prompts
    return install


# --- call_llm_text -----------------------------------------------------------

def test_good_first_answer(llm, capsys):
    prompts = llm(GOOD)
    assert call_llm_text("p", min_len=30, label="Report") == GOOD
    assert len(prompts) == 1
    assert "[llm]" not in capsys.readouterr().out


@pytest.mark.parametrize("bad", BAD_REPLIES)
def test_bad_then_good(llm, capsys, bad):
    prompts = llm(bad, GOOD)
    assert call_llm_text("p", min_len=30, label="Report") == GOOD
    assert len(prompts) == 2
    assert "[llm] Report: invalid answer (attempt 1/2), retrying" in capsys.readouterr().out


@pytest.mark.parametrize("bad", BAD_REPLIES)
def test_retry_is_checked_too(llm, capsys, bad):
    prompts = llm(bad, "User Safety: safe")
    assert call_llm_text("p", min_len=30, label="Report") == f"Report {INVALID}"
    assert len(prompts) == 2
    log = capsys.readouterr().out
    assert "[llm] Report: invalid answer after 2 attempts, using placeholder" in log
    assert "User Safety" not in log  # the bad answer is never logged


def test_min_len_is_respected(llm):
    llm("Too short reply here.", "Also short.")
    assert call_llm_text("p", min_len=30, label="Comparison") == f"Comparison {INVALID}"
    llm("Alice ranked higher.")
    assert call_llm_text("p", min_len=15, label="Answer") == "Alice ranked higher."


@pytest.mark.parametrize("script", [
    [LLMError("LLM call failed after 3 attempts (HTTP 503: down)")],
    ["", LLMError("LLM call failed after 3 attempts (HTTP 503: down)")],
], ids=["first-attempt", "on-retry"])
def test_llmerror_gives_unreachable_placeholder(llm, capsys, script):
    llm(*script)
    assert call_llm_text("p", label="Answer") == f"Answer {UNREACHABLE}"
    assert "[llm] Answer: LLM unavailable (LLM call failed after 3 attempts (HTTP 503" in capsys.readouterr().out


# --- the nodes ---------------------------------------------------------------

def shortlist(n=3):
    return [{"candidate_name": f"Cand{i} Smith", "match_score": 90 - i, "matched_skills": ["Python"],
             "relevant_excerpts": ["..."], "detailed_report": GOOD} for i in range(n)]


def state(**overrides):
    base = {"requirements": {"must_have_skills": ["Python"]}, "candidate_shortlist": shortlist(),
            "conversation_history": [], "last_user_message": "why is Cand0 first?"}
    base.update(overrides)
    return base


def test_generate_report_never_stores_a_bad_answer(llm):
    # candidate 0: bad, bad -> placeholder; candidate 1: bad, good; candidate 2: unreachable
    llm("User Safety: safe", "Response: User Safety: safe", "", GOOD, LLMError("down"))
    s = state(candidate_shortlist=[{k: v for k, v in c.items() if k != "detailed_report"} for c in shortlist()])
    reports = [c["detailed_report"] for c in matching_agent.generate_report(s)["candidate_shortlist"]]
    assert reports == [f"Report {INVALID}", GOOD, f"Report {UNREACHABLE}"]
    assert not any("Safety" in r for r in reports)


@pytest.mark.parametrize("node, label", [
    (matching_agent.compare_candidates, "Comparison"),
    (matching_agent.generate_interview_questions, "Interview questions"),
    (matching_agent.explain_ranking, "Answer"),
])
@pytest.mark.parametrize("script, suffix", [
    (["User Safety: safe", "safety: safe"], INVALID),
    ([LLMError("LLM call failed, not retried (HTTP 401: bad key)")], UNREACHABLE),
], ids=["invalid", "unreachable"])
def test_chat_nodes_show_placeholder_instead_of_crashing(llm, capsys, node, label, script, suffix):
    llm(*script)
    s = state()
    out = node(s)
    expected = f"{label} {suffix}"
    assert out["conversation_history"][-1] == {"role": "assistant", "content": expected}
    assert expected in capsys.readouterr().out


@pytest.mark.parametrize("node", [
    matching_agent.compare_candidates,
    matching_agent.generate_interview_questions,
    matching_agent.explain_ranking,
])
def test_chat_nodes_pass_good_answers_through(llm, node):
    prompts = llm(GOOD)
    out = node(state())
    assert out["conversation_history"][-1]["content"] == GOOD
    assert len(prompts) == 1


# --- placeholders ------------------------------------------------------------

@pytest.mark.parametrize("label", ["Report", "Comparison", "Interview questions", "Answer"])
@pytest.mark.parametrize("suffix", [INVALID, UNREACHABLE])
def test_is_placeholder_recognises_every_placeholder(label, suffix):
    assert matching_agent.is_placeholder(f"{label} {suffix}")


@pytest.mark.parametrize("text", [
    GOOD, None, "", "Report unavailable", "Report unavailable: the model returned an invalid answer. Also...",
    "Note: Report unavailable: the model could not be reached",
])
def test_is_placeholder_rejects_other_text(text):
    assert not matching_agent.is_placeholder(text)


def test_final_recommendation_skips_candidates_without_a_report(llm, capsys):
    rec = '{"recommendation": "hire", "confidence": "high", "justification": "Strong fit."}'
    prompts = llm(rec)  # only one LLM call is expected
    s = state()
    s["candidate_shortlist"][0]["detailed_report"] = f"Report {INVALID}"
    s["candidate_shortlist"][1]["detailed_report"] = f"Report {UNREACHABLE}"
    out = matching_agent.final_recommendation(s)["candidate_shortlist"]
    assert len(prompts) == 1 and "Cand2 Smith" in prompts[0]
    assert out[0]["final_verdict"] == out[1]["final_verdict"] == {
        "recommendation": "unknown", "confidence": "low",
        "justification": "Could not generate recommendation: candidate report unavailable"}
    assert out[0]["final_verdict"] is not out[1]["final_verdict"]
    assert out[2]["final_verdict"]["recommendation"] == "hire"
    assert "Cand0 Smith: report unavailable, skipping LLM call" in capsys.readouterr().out

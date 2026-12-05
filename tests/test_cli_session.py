"""run_cli keeps the session open after an unexpected error. The real compiled graph runs with
input(), call_llm, match and time.sleep patched; no network, no ChromaDB."""
import builtins
import json

import pytest

import matching_agent

REQ_JSON = json.dumps({"must_have_skills": ["Python"], "nice_to_have_skills": [], "min_years_experience": 3})
REC_JSON = json.dumps({"recommendation": "hire", "confidence": "high", "justification": "Strong fit."})
REPORT = "Strong Python background with relevant backend experience; no major gaps found."


def candidate(name, score):
    return {"candidate_name": name, "match_score": score, "matched_skills": ["Python"],
            "relevant_excerpts": ["Python developer"], "filepath": f"resumes/{name}.txt"}


def initial_state():
    return {"conversation_history": [], "job_description": "", "requirements": {},
            "candidate_shortlist": [], "last_user_message": "TITLE: Backend Developer", "next_action": ""}


@pytest.fixture
def session(monkeypatch):
    """Patches the outside world. `inputs` are typed by the user in order; `llm` maps a
    prompt to a reply or raises; `match` returns a shortlist or raises."""
    def install(inputs, llm=None, match=None):
        typed = list(inputs)

        def fake_input(_prompt=""):
            if not typed:
                raise EOFError
            item = typed.pop(0)
            if isinstance(item, BaseException):
                raise item
            return item

        def default_llm(prompt):
            if "Classify the user's intent" in prompt:
                return "compare"
            if "must_have_skills" in prompt and "Return ONLY the JSON" in prompt and "hiring" not in prompt:
                return REQ_JSON
            if "final hiring recommendation" in prompt:
                return REC_JSON
            return REPORT

        monkeypatch.setattr(builtins, "input", fake_input)
        monkeypatch.setattr(matching_agent.time, "sleep", lambda s: None)
        monkeypatch.setattr(matching_agent, "call_llm", llm or default_llm)
        monkeypatch.setattr(matching_agent, "match",
                            match or (lambda *a, **k: [candidate("Alice Smith", 90), candidate("Bob Jones", 80)]))
        return typed
    return install


def test_normal_session_ends_on_done(session, capsys):
    session(["done"])
    final = matching_agent.run_cli(initial_state())
    assert [c["final_verdict"]["recommendation"] for c in final["candidate_shortlist"]] == ["hire", "hire"]
    assert "[error]" not in capsys.readouterr().out


def test_error_in_a_turn_keeps_session_open(session, capsys):
    calls = {"n": 0}

    def flaky_llm(prompt):
        if "Compare these candidates" in prompt:
            calls["n"] += 1
            if calls["n"] == 1:
                raise RuntimeError("unexpected failure in compare")
        if "Classify the user's intent" in prompt:
            return "compare"
        if "final hiring recommendation" in prompt:
            return REC_JSON
        if "Return ONLY the JSON" in prompt:
            return REQ_JSON
        return REPORT

    remaining = session(["compare Alice and Bob", "compare Alice and Bob", "done"], llm=flaky_llm)
    final = matching_agent.run_cli(initial_state())

    out = capsys.readouterr().out
    assert "[error] The last step failed: RuntimeError: unexpected failure in compare" in out
    assert "Your session is still open" in out
    assert remaining == []                    # all three inputs were read: the session waited for more
    assert calls["n"] == 2                    # the second compare ran after the error
    assert final["candidate_shortlist"][0]["final_verdict"]["recommendation"] == "hire"  # state kept
    assert final["conversation_history"][-1]["content"] == "done"


def test_error_before_first_turn_still_waits_for_input(session, capsys):
    def broken_match(*a, **k):
        raise ConnectionError("ChromaDB is not reachable")

    remaining = session(["done"], match=broken_match)
    final = matching_agent.run_cli(initial_state())
    out = capsys.readouterr().out
    assert "[error] The last step failed: ConnectionError: ChromaDB is not reachable" in out
    assert remaining == []
    assert final["candidate_shortlist"] == []


def test_resume_does_not_rerun_the_pipeline(session):
    searches = {"n": 0}

    def counting_match(*a, **k):
        searches["n"] += 1
        return [candidate("Alice Smith", 90)]

    def llm(prompt):
        if "Classify the user's intent" in prompt:
            return "explain"
        if "answer the user's question" in prompt:
            raise ValueError("boom")
        if "final hiring recommendation" in prompt:
            return REC_JSON
        if "Return ONLY the JSON" in prompt:
            return REQ_JSON
        return REPORT

    session(["why is Alice first?", "done"], llm=llm, match=counting_match)
    matching_agent.run_cli(initial_state())
    assert searches["n"] == 1                 # resumed at human_feedback, not from parse_jd


@pytest.mark.parametrize("stop", [EOFError(), KeyboardInterrupt()], ids=["eof", "ctrl-c"])
def test_closed_input_ends_session_cleanly(session, capsys, stop):
    session([stop])
    final = matching_agent.run_cli(initial_state())
    assert "[session] Input closed, ending the session." in capsys.readouterr().out
    assert len(final["candidate_shortlist"]) == 2


def test_step_limit_continues_the_session(session, capsys):
    # each explain turn is 2 steps; a tiny limit is hit mid-conversation
    def llm(prompt):
        if "Classify the user's intent" in prompt:
            return "explain"
        if "final hiring recommendation" in prompt:
            return REC_JSON
        if "Return ONLY the JSON" in prompt:
            return REQ_JSON
        return REPORT

    remaining = session(["why?"] * 6 + ["done"], llm=llm)
    final = matching_agent.run_cli(initial_state(), recursion_limit=10)
    out = capsys.readouterr().out
    assert "[session] Reached the step limit (10) for this run; continuing the session." in out
    assert remaining == []
    assert final["conversation_history"][-1]["content"] == "done"


def test_route_start():
    assert matching_agent.route_start({"next_action": ""}) == "parse_jd"
    assert matching_agent.route_start({}) == "parse_jd"
    assert matching_agent.route_start({"next_action": matching_agent.RESUME}) == "human_feedback"

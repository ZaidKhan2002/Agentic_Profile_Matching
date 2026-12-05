"""extract_requirements, final_recommendation and human_feedback on top of the robust helpers.
call_llm, input() and time.sleep are patched; no network."""
import builtins
import copy
import json

import pytest

import matching_agent
from matching_agent import LLMError, normalise_intent

REQ = {"must_have_skills": ["Python", "SQL"], "nice_to_have_skills": ["AWS"], "min_years_experience": 5}
EMPTY_REQ = {"must_have_skills": [], "nice_to_have_skills": [], "min_years_experience": 0}
REC = {"recommendation": "hire", "confidence": "high", "justification": "Strong fit."}
UNKNOWN = {"recommendation": "unknown", "confidence": "low", "justification": "Could not generate recommendation"}


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(matching_agent.time, "sleep", lambda s: None)


@pytest.fixture
def llm(monkeypatch):
    """Scripts call_llm: strings are returned, exceptions raised. Records prompts."""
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


# --- extract_requirements ----------------------------------------------------

def first_run_state():
    return {"job_description": "TITLE: Backend Developer\nREQUIRED_SKILLS: Python, SQL",
            "requirements": {}, "last_user_message": "jd_01.txt"}


def refine_state(requirements, message="only need 3+ years"):
    return {"job_description": "JD", "requirements": requirements, "last_user_message": message}


def test_extract_first_run_valid(llm):
    prompts = llm("```json\n" + json.dumps(dict(REQ, min_years_experience="5")) + "\n```")
    out = matching_agent.extract_requirements(first_run_state())
    assert out["requirements"] == REQ
    assert len(prompts) == 1


def test_extract_retries_3plus_then_valid(llm):
    prompts = llm(json.dumps(dict(REQ, min_years_experience="3+")), json.dumps(REQ))
    assert matching_agent.extract_requirements(first_run_state())["requirements"] == REQ
    assert len(prompts) == 2


def test_extract_first_run_invalid_twice_gives_empty_defaults(llm):
    prompts = llm("I can't help with that request today.", '["Python", "SQL", "AWS"]')
    assert matching_agent.extract_requirements(first_run_state())["requirements"] == EMPTY_REQ
    assert len(prompts) == 2


def test_extract_refinement_invalid_keeps_previous_without_mutating_state(llm):
    state = refine_state(copy.deepcopy(REQ))
    llm(json.dumps({"min_years_experience": 3}), json.dumps({"min_years_experience": 3}))
    out = matching_agent.extract_requirements(state)
    assert out["requirements"] == REQ
    assert out["requirements"] is not state["requirements"]
    out["requirements"]["must_have_skills"].append("Mutated")
    assert state["requirements"] == REQ


def test_extract_safety_net_restores_emptied_lists(llm, capsys):
    state = refine_state(copy.deepcopy(REQ))
    llm(json.dumps({"must_have_skills": [], "nice_to_have_skills": [], "min_years_experience": 3}))
    out = matching_agent.extract_requirements(state)
    assert out["requirements"] == dict(REQ, min_years_experience=3)
    assert out["requirements"]["must_have_skills"] is not state["requirements"]["must_have_skills"]
    assert "'must_have_skills' was unexpectedly emptied" in capsys.readouterr().out


def test_extract_safety_net_does_not_invent_skills_on_first_run(llm):
    llm(json.dumps(EMPTY_REQ))
    assert matching_agent.extract_requirements(first_run_state())["requirements"] == EMPTY_REQ


@pytest.mark.parametrize("state, expected", [
    (refine_state(copy.deepcopy(REQ)), REQ),
    (first_run_state(), EMPTY_REQ),
], ids=["refinement", "first-run"])
def test_extract_llmerror_falls_back(llm, state, expected):
    prompts = llm(LLMError("LLM call failed after 3 attempts (HTTP 429: rate limited)"))
    assert matching_agent.extract_requirements(state)["requirements"] == expected
    assert len(prompts) == 1


# --- final_recommendation ----------------------------------------------------

def rec_state(n):
    return {
        "requirements": {"must_have_skills": ["Python"]},
        "candidate_shortlist": [
            {"candidate_name": f"Candidate {i}", "match_score": 90 - i,
             "matched_skills": ["Python"], "detailed_report": "Solid Python background."}
            for i in range(n)
        ],
    }


def verdicts(result):
    return [c.get("final_verdict") for c in result["candidate_shortlist"]]


def test_final_normalises_values(llm):
    llm(json.dumps({"recommendation": "No_Hire", "confidence": " Medium ", "justification": " Gaps. "}))
    assert verdicts(matching_agent.final_recommendation(rec_state(1))) == [
        {"recommendation": "no-hire", "confidence": "medium", "justification": "Gaps."}]


def test_final_unknown_from_llm_is_retried_then_falls_back(llm):
    bad = json.dumps(dict(REC, recommendation="unknown"))
    prompts = llm(bad, bad)
    assert verdicts(matching_agent.final_recommendation(rec_state(1))) == [UNKNOWN]
    assert len(prompts) == 2


@pytest.mark.parametrize("reply", [
    json.dumps({"verdict": "hire", "why": "good"}),     # wrong keys: used to KeyError on print
    json.dumps({"recommendation": "hire"}),             # missing confidence
    json.dumps([REC]),                                  # array
], ids=["wrong-keys", "missing-key", "array"])
def test_final_wrong_shape_does_not_crash(llm, reply):
    prompts = llm(reply, reply)
    assert verdicts(matching_agent.final_recommendation(rec_state(1))) == [UNKNOWN]
    assert len(prompts) == 2


def test_final_fallback_is_a_fresh_dict_per_candidate(llm):
    llm(*["not json at all, sorry"] * 4)
    v = verdicts(matching_agent.final_recommendation(rec_state(2)))
    assert v[0] == v[1] == UNKNOWN and v[0] is not v[1]


def test_final_llmerror_on_one_candidate_does_not_stop_the_rest(llm):
    prompts = llm(LLMError("LLM call failed, not retried (HTTP 401: bad key)"), json.dumps(REC))
    assert verdicts(matching_agent.final_recommendation(rec_state(2))) == [UNKNOWN, REC]
    assert len(prompts) == 2


# --- human_feedback ----------------------------------------------------------

def feedback(monkeypatch, user_input="compare Alice and Bob"):
    monkeypatch.setattr(builtins, "input", lambda _prompt="": user_input)
    return matching_agent.human_feedback({"conversation_history": []})


@pytest.mark.parametrize("raw, expected", [
    ("compare", "compare"),
    ("  Compare.\n", "compare"),
    ('"explain"', "explain"),
    ("`research`", "research"),
    ("**interview_questions**", "interview_questions"),
    ("Interview Questions", "interview_questions"),
    ("interview-questions!", "interview_questions"),
    ("Refine-Requirements", "refine_requirements"),
    ("'end'", "end"),
])
def test_normalise_intent(raw, expected):
    assert normalise_intent(raw) == expected


@pytest.mark.parametrize("raw", ["Category: compare", "I think they want to compare", "", None])
def test_normalise_intent_does_not_guess(raw):
    assert normalise_intent(raw) not in matching_agent.VALID_INTENTS


def test_feedback_valid_label_first_try(monkeypatch, llm):
    prompts = llm("**Compare**")
    out = feedback(monkeypatch)
    assert out == {"last_user_message": "compare Alice and Bob", "next_action": "compare"}
    assert len(prompts) == 1


def test_feedback_unknown_then_valid(monkeypatch, llm):
    prompts = llm("The user wants a comparison.", "compare")
    assert feedback(monkeypatch)["next_action"] == "compare"
    assert len(prompts) == 2
    for intent in matching_agent.VALID_INTENTS:
        assert intent in prompts[1].split("Your previous answer")[1]
    assert "The user wants a comparison." not in prompts[1]


def test_feedback_unknown_twice_defaults_to_explain(monkeypatch, llm, capsys):
    prompts = llm("hmm", "not sure")
    assert feedback(monkeypatch)["next_action"] == "explain"
    assert len(prompts) == 2
    assert "Unrecognized intent after retry, defaulting to 'explain'" in capsys.readouterr().out


def test_feedback_llmerror_defaults_to_explain_without_retry(monkeypatch, llm, capsys):
    prompts = llm(LLMError("LLM call failed after 3 attempts (HTTP 503: down)"))
    assert feedback(monkeypatch)["next_action"] == "explain"
    assert len(prompts) == 1
    assert "LLM unavailable" in capsys.readouterr().out


def test_feedback_done_makes_no_llm_call(monkeypatch, llm):
    prompts = llm()
    assert feedback(monkeypatch, "  Done ")["next_action"] == "end"
    assert prompts == []

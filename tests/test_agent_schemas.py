"""RequirementsOut and RecommendationOut: what the LLM may and may not return."""
import pytest
from pydantic import ValidationError

from agent_schemas import RecommendationOut, RequirementsOut


def req(**overrides):
    data = {"must_have_skills": ["Python"], "nice_to_have_skills": [], "min_years_experience": 3}
    data.update(overrides)
    return RequirementsOut.model_validate(data)


def rec(**overrides):
    data = {"recommendation": "hire", "confidence": "high", "justification": "Strong fit."}
    data.update(overrides)
    return RecommendationOut.model_validate(data)


# --- RequirementsOut ---------------------------------------------------------

@pytest.mark.parametrize("value, expected", [(5, 5), ("5", 5), (" 5 ", 5), (0, 0), (5.0, 5)])
def test_years_accepted(value, expected):
    assert req(min_years_experience=value).min_years_experience == expected


@pytest.mark.parametrize("value", ["3+", "five", "", -1, 2.5, True, False, None, [3]])
def test_years_rejected(value):
    with pytest.raises(ValidationError):
        req(min_years_experience=value)


def test_years_required():
    with pytest.raises(ValidationError):
        RequirementsOut.model_validate({"must_have_skills": ["Python"]})


def test_skills_stripped_and_empty_dropped():
    out = req(must_have_skills=[" Python ", "", "  ", "SQL"], nice_to_have_skills=["\tAWS\n", ""])
    assert out.must_have_skills == ["Python", "SQL"]
    assert out.nice_to_have_skills == ["AWS"]


def test_nice_to_have_defaults_to_empty_and_must_have_may_be_empty():
    out = RequirementsOut.model_validate({"must_have_skills": [], "min_years_experience": 0})
    assert out.must_have_skills == [] and out.nice_to_have_skills == []


def test_must_have_required():
    with pytest.raises(ValidationError):
        RequirementsOut.model_validate({"min_years_experience": 2})


@pytest.mark.parametrize("skills", ["Python, SQL", [5], [None], {"a": 1}, None])
def test_skills_wrong_type_rejected(skills):
    with pytest.raises(ValidationError):
        req(must_have_skills=skills)


def test_extra_keys_ignored():
    out = req(notes="ignore me", must_have_skills=["Go"])
    assert out.model_dump() == {"must_have_skills": ["Go"], "nice_to_have_skills": [], "min_years_experience": 3}


# --- RecommendationOut -------------------------------------------------------

@pytest.mark.parametrize("value, expected", [
    ("hire", "hire"), ("HIRE", "hire"), (" Hire ", "hire"),
    ("no-hire", "no-hire"), ("No_Hire", "no-hire"), ("NO HIRE", "no-hire"), ("no  hire", "no-hire"),
    ("hire with reservations", "hire with reservations"),
    ("Hire-With-Reservations", "hire with reservations"),
    ("hire_with_reservations", "hire with reservations"),
])
def test_recommendation_normalised(value, expected):
    assert rec(recommendation=value).recommendation == expected


@pytest.mark.parametrize("value", ["unknown", "Unknown", "maybe", "", "strong hire", None, 1])
def test_recommendation_rejected(value):
    with pytest.raises(ValidationError):
        rec(recommendation=value)


@pytest.mark.parametrize("value, expected", [("low", "low"), ("Medium", "medium"), (" HIGH ", "high")])
def test_confidence_normalised(value, expected):
    assert rec(confidence=value).confidence == expected


@pytest.mark.parametrize("value", ["very high", "unknown", "", None])
def test_confidence_rejected(value):
    with pytest.raises(ValidationError):
        rec(confidence=value)


@pytest.mark.parametrize("value", ["", "   ", None, 5])
def test_justification_must_be_non_empty_string(value):
    with pytest.raises(ValidationError):
        rec(justification=value)


def test_justification_stripped_and_extra_keys_ignored():
    out = rec(justification="  Good fit.  ", score=99)
    assert out.model_dump() == {"recommendation": "hire", "confidence": "high", "justification": "Good fit."}

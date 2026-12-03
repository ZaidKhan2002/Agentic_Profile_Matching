from rag_engine.models import Requirements
import matching_agent


def test_agent_dict_maps_min_years_experience():
    req = Requirements.from_agent_dict(
        {"must_have_skills": ["Python"], "min_years_experience": 4}
    )
    assert req.min_years == 4 and req.must_have_skills == ["Python"]


def test_agent_dict_handles_missing_and_bad_values():
    assert Requirements.from_agent_dict(None).min_years == 0
    assert Requirements.from_agent_dict({"min_years_experience": None}).min_years == 0
    assert Requirements.from_agent_dict({"min_years_experience": "3+"}).min_years == 0


def test_search_resumes_passes_refined_requirements(monkeypatch):
    captured = {}

    def fake_match(query, requirements, mode, top_k):
        captured["req"] = requirements
        return []

    monkeypatch.setattr(matching_agent, "match", fake_match)
    state = {
        "job_description": "JD text",
        "requirements": {"must_have_skills": ["Python"],
                         "nice_to_have_skills": [],
                         "min_years_experience": 4},
    }
    matching_agent.search_resumes(state)
    assert captured["req"].min_years == 4
    assert captured["req"].must_have_skills == ["Python"]
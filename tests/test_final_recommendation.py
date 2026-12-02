"""Regression test: final_recommendation must call the LLM once per candidate,
retrying only when the response looks bad. No network calls are made."""
import json
import os
import unittest
from unittest import mock

# matching_agent builds its OpenAI client at import; a dummy key is enough
# because call_llm is mocked below.
os.environ.setdefault("OPENROUTER_API_KEY", "test-dummy-key")

import matching_agent  # noqa: E402

GOOD = json.dumps({"recommendation": "hire", "confidence": "high", "justification": "Strong fit."})


def make_state(n):
    shortlist = [
        {
            "candidate_name": f"Candidate {i}",
            "match_score": 90 - i,
            "matched_skills": ["Python"],
            "detailed_report": "report",
        }
        for i in range(n)
    ]
    return {"candidate_shortlist": shortlist, "requirements": {"must_have_skills": ["Python"]}}


class FinalRecommendationTest(unittest.TestCase):
    def test_one_call_per_candidate_when_response_is_good(self):
        with mock.patch.object(matching_agent, "call_llm", return_value=GOOD) as llm:
            result = matching_agent.final_recommendation(make_state(7))
        self.assertEqual(llm.call_count, 5)  # only the top 5 are judged
        verdicts = [c.get("final_verdict") for c in result["candidate_shortlist"]]
        self.assertTrue(all(v["recommendation"] == "hire" for v in verdicts[:5]))
        self.assertTrue(all(v is None for v in verdicts[5:]))

    def test_retries_once_on_suspicious_response(self):
        replies = iter(["User Safety: safe", GOOD, GOOD])
        with mock.patch.object(matching_agent, "call_llm", side_effect=lambda _: next(replies)) as llm:
            result = matching_agent.final_recommendation(make_state(2))
        self.assertEqual(llm.call_count, 3)  # 2 for the first candidate, 1 for the second
        for c in result["candidate_shortlist"]:
            self.assertEqual(c["final_verdict"]["recommendation"], "hire")


if __name__ == "__main__":
    unittest.main()

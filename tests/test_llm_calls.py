"""call_llm retry/backoff, the lazy OpenRouter client, and looks_bad.

No network calls: _get_client is replaced by a fake whose create() replays a script of
replies and errors, and time.sleep is patched so backoff delays are recorded, not slept.
"""
import json
from types import SimpleNamespace

import httpx2  # the HTTP library openai 3.x builds its errors on
import openai
import pytest

import matching_agent
from matching_agent import LLMError, call_llm, looks_bad

_REQUEST = httpx2.Request("POST", "https://openrouter.ai/api/v1/chat/completions")


def status_error(code):
    response = httpx2.Response(code, request=_REQUEST)
    cls = {429: openai.RateLimitError, 400: openai.BadRequestError,
           401: openai.AuthenticationError, 404: openai.NotFoundError}.get(code)
    if cls is None:
        cls = openai.InternalServerError if code >= 500 else openai.APIStatusError
    return cls(f"status {code}", response=response, body=None)


def reply(content):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])


class FakeClient:
    """Replays `script` in order: exceptions are raised, anything else is returned."""

    def __init__(self, script):
        self.script = list(script)
        self.calls = 0
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls += 1
        item = self.script.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item


@pytest.fixture
def sleeps(monkeypatch):
    recorded = []
    monkeypatch.setattr(matching_agent.time, "sleep", recorded.append)
    return recorded


@pytest.fixture
def use_client(monkeypatch):
    def install(*script):
        client = FakeClient(script)
        monkeypatch.setattr(matching_agent, "_get_client", lambda: client)
        return client
    return install


# --- lazy client -------------------------------------------------------------

def test_import_creates_no_client_and_needs_no_key():
    # fresh interpreter so the import is real; reloading here would swap LLMError for other tests
    import os
    import subprocess
    import sys
    env = {k: v for k, v in os.environ.items() if k != "OPENROUTER_API_KEY"}
    code = "import matching_agent; assert matching_agent._client is None"
    result = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True,
                            cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    assert result.returncode == 0, result.stderr


def test_get_client_is_lazy_cached_and_configured(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setattr(matching_agent, "_client", None)
    first = matching_agent._get_client()
    assert matching_agent._get_client() is first
    assert first.timeout == 60
    assert first.max_retries == 0  # call_llm owns the retry loop
    assert str(first.base_url).startswith("https://openrouter.ai/api/v1")


# --- call_llm ----------------------------------------------------------------

def test_returns_content(use_client, sleeps):
    client = use_client(reply("hello"))
    assert call_llm("hi") == "hello"
    assert client.calls == 1 and sleeps == []


@pytest.mark.parametrize("response", [reply(None), SimpleNamespace(choices=[]), SimpleNamespace(choices=None)])
def test_never_returns_none(use_client, sleeps, response):
    use_client(response)
    assert call_llm("hi") == ""


@pytest.mark.parametrize("error", [
    status_error(429),
    openai.APIConnectionError(request=_REQUEST),
    openai.APITimeoutError(request=_REQUEST),
    status_error(500),
    status_error(503),
], ids=["429", "connection", "timeout", "500", "503"])
def test_retries_transient_errors_with_backoff(use_client, sleeps, error):
    client = use_client(error, error, reply("ok"))
    assert call_llm("hi") == "ok"
    assert client.calls == 3
    assert sleeps == [1, 2]


def test_raises_llmerror_after_last_attempt(use_client, sleeps):
    last = status_error(503)
    client = use_client(status_error(429), openai.APITimeoutError(request=_REQUEST), last)
    with pytest.raises(LLMError) as excinfo:
        call_llm("hi")
    assert client.calls == 3
    assert sleeps == [1, 2]
    assert excinfo.value.__cause__ is last
    assert "503" in str(excinfo.value) and "3 attempts" in str(excinfo.value)


def test_timeout_message_names_the_error_type(use_client, sleeps):
    use_client(*[openai.APITimeoutError(request=_REQUEST)] * 3)
    with pytest.raises(LLMError, match="APITimeoutError"):
        call_llm("hi")


@pytest.mark.parametrize("code", [400, 401, 404, 422])
def test_no_retry_on_other_4xx(use_client, sleeps, code):
    error = status_error(code)
    client = use_client(error, reply("never reached"))
    with pytest.raises(LLMError) as excinfo:
        call_llm("hi")
    assert client.calls == 1
    assert sleeps == []
    assert excinfo.value.__cause__ is error
    assert f"HTTP {code}" in str(excinfo.value)


# --- looks_bad ---------------------------------------------------------------

REPORT = ("Jane is a strong backend candidate with five years of Python and SQL, "
          "and has deployed services on AWS; the only gap is Kubernetes.")


@pytest.mark.parametrize("text", [
    None, 42, b"bytes", ["list"],
    "", "   \n\t ",
    "too short",                       # < 15 chars
    "User Safety: safe",
    "Response: User Safety: safe",
    "safety: safe",
    "SAFETY:SAFE",
    "User Safety: unsafe\nS1: Violent Crimes",
    "Here is the report you asked for.\nUser Safety: safe",  # tag past the first 20 chars
])
def test_looks_bad_true(text):
    assert looks_bad(text) is True


@pytest.mark.parametrize("text", [
    REPORT,
    '{"recommendation": "hire", "confidence": "high", "justification": "Good."}',
    "Patient safety is central to this healthcare role.",  # mentions safety, no tag
    "x" * 15,                                                # exactly min_len
    REPORT + " " + "Detail. " * 20 + "User Safety: safe",   # tag in a reply >= 200 chars
])
def test_looks_bad_false(text):
    assert looks_bad(text) is False


def test_looks_bad_min_len():
    assert looks_bad("a" * 29, min_len=30) is True
    assert looks_bad("a" * 30, min_len=30) is False


# --- nodes use looks_bad -----------------------------------------------------

def test_generate_report_retries_on_prefixed_moderation_tag(monkeypatch):
    replies = iter(["Response: User Safety: safe", REPORT])
    calls = []
    monkeypatch.setattr(matching_agent, "call_llm", lambda p: calls.append(p) or next(replies))
    state = {
        "requirements": {"must_have_skills": ["Python"]},
        "candidate_shortlist": [{"candidate_name": "Jane Doe", "match_score": 80,
                                 "matched_skills": ["Python"], "relevant_excerpts": ["..."]}],
    }
    result = matching_agent.generate_report(state)
    assert len(calls) == 2
    assert result["candidate_shortlist"][0]["detailed_report"] == REPORT


def test_final_recommendation_retries_on_prefixed_moderation_tag(monkeypatch):
    good = json.dumps({"recommendation": "hire", "confidence": "high", "justification": "Fit."})
    replies = iter(["Response: User Safety: safe", good])
    calls = []
    monkeypatch.setattr(matching_agent, "call_llm", lambda p: calls.append(p) or next(replies))
    state = {
        "requirements": {"must_have_skills": ["Python"]},
        "candidate_shortlist": [{"candidate_name": "Jane Doe", "match_score": 80,
                                 "matched_skills": ["Python"], "detailed_report": REPORT}],
    }
    result = matching_agent.final_recommendation(state)
    assert len(calls) == 2
    assert result["candidate_shortlist"][0]["final_verdict"]["recommendation"] == "hire"


def test_records_the_model_the_api_reports(use_client, sleeps, monkeypatch):
    monkeypatch.setattr(matching_agent, "last_response_model", None)
    response = reply("hello")
    response.model = "some-vendor/some-model:free"
    use_client(response)
    call_llm("hi")
    assert matching_agent.last_response_model == "some-vendor/some-model:free"

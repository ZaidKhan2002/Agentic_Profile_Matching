"""run_query's tool loop: bad tool calls become error results, and the loop is bounded.
A fake OpenAI client replays scripted messages; no network."""
import json
from types import SimpleNamespace

import pytest

from file_assistant import llm_file_assistant as fa


def tool_call(name, arguments, call_id="call_1"):
    return SimpleNamespace(id=call_id, function=SimpleNamespace(name=name, arguments=arguments))


def asks_for(*calls):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=None, tool_calls=list(calls)))])


def answers(text):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text, tool_calls=None))])


class FakeClient:
    def __init__(self, *responses):
        self.responses = list(responses)
        self.requests = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        # snapshot the messages: run_query keeps appending to the same list
        self.requests.append(dict(kwargs, messages=list(kwargs["messages"])))
        return self.responses.pop(0)

    def tool_results(self, request_index):
        return [json.loads(m["content"]) for m in self.requests[request_index]["messages"]
                if isinstance(m, dict) and m.get("role") == "tool"]


@pytest.fixture
def client(monkeypatch):
    def install(*responses):
        fake = FakeClient(*responses)
        monkeypatch.setattr(fa, "_get_client", lambda: fake)
        return fake
    return install


def test_plain_answer_without_tools(client, capsys):
    fake = client(answers("Hello."))
    fa.run_query("hi")
    assert capsys.readouterr().out.strip() == "Hello."
    assert len(fake.requests) == 1 and "tools" in fake.requests[0]


def test_one_tool_round_then_answer(client, capsys, tmp_path):
    (tmp_path / "a.txt").write_text("x")
    fake = client(asks_for(tool_call("list_files", json.dumps({"directory": str(tmp_path)}))), answers("One file."))
    fa.run_query("list files")
    assert capsys.readouterr().out.strip().endswith("One file.")
    assert len(fake.requests) == 2
    [result] = fake.tool_results(1)
    assert result["success"] is True


def test_read_file_tool_accepts_schema_argument_name(client, tmp_path):
    path = tmp_path / "resume.txt"
    path.write_text("NAME\nJane Doe")
    fake = client(asks_for(tool_call("read_file", json.dumps({"filepath": str(path)}))), answers("Read it."))
    fa.run_query("read it")
    [result] = fake.tool_results(1)
    assert result["success"] is True and "Jane Doe" in result["content"]


@pytest.mark.parametrize("call, expected", [
    (tool_call("list_files", '{"directory": '), "are not valid JSON"),
    (tool_call("list_files", '["."]'), "must be a JSON object, got list"),
    (tool_call("list_files", '"."'), "must be a JSON object, got str"),
    (tool_call("delete_everything", "{}"), "unknown tool 'delete_everything'; available tools: read_file"),
    (tool_call("read_file", json.dumps({"filepath": "/no/such/file.txt"})), "read_file failed: FileNotFoundError"),
    (tool_call("list_files", json.dumps({"dir": "."})), "list_files failed: TypeError"),
], ids=["bad-json", "array", "string", "unknown-tool", "tool-raises", "wrong-arg"])
def test_bad_tool_call_becomes_error_result_and_model_recovers(client, capsys, call, expected):
    fake = client(asks_for(call), answers("Sorry, that did not work."))
    fa.run_query("do it")
    [result] = fake.tool_results(1)
    assert result["success"] is False
    assert expected in result["error"]
    out = capsys.readouterr().out
    assert "[run_query] Tool error:" in out and out.strip().endswith("Sorry, that did not work.")


def test_every_tool_call_gets_a_result_even_when_one_fails(client, tmp_path):
    fake = client(
        asks_for(tool_call("nope", "{}", "c1"),
                 tool_call("list_files", json.dumps({"directory": str(tmp_path)}), "c2")),
        answers("Done."),
    )
    fa.run_query("two calls")
    tool_msgs = [m for m in fake.requests[1]["messages"] if isinstance(m, dict) and m.get("role") == "tool"]
    assert [m["tool_call_id"] for m in tool_msgs] == ["c1", "c2"]
    assert [json.loads(m["content"])["success"] for m in tool_msgs] == [False, True]


def test_model_can_retry_after_an_error(client, tmp_path):
    fake = client(
        asks_for(tool_call("list_files", "{bad json")),
        asks_for(tool_call("list_files", json.dumps({"directory": str(tmp_path)}))),
        answers("Fixed it."),
    )
    fa.run_query("list")
    assert len(fake.requests) == 3
    assert all("tools" in r for r in fake.requests)


def test_tool_loop_is_bounded(client, capsys, tmp_path):
    looping = asks_for(tool_call("list_files", json.dumps({"directory": str(tmp_path)})))
    fake = client(*[looping] * fa.MAX_TOOL_ITERATIONS, answers("Final answer."))
    fa.run_query("loop forever")
    assert len(fake.requests) == fa.MAX_TOOL_ITERATIONS + 1
    assert all("tools" in r for r in fake.requests[:-1])
    assert "tools" not in fake.requests[-1]  # the last request forces an answer
    out = capsys.readouterr().out
    assert f"Reached {fa.MAX_TOOL_ITERATIONS} tool rounds" in out
    assert out.strip().endswith("Final answer.")

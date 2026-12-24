"""Unit tests for the query router (client/agent/router.py).

Focus: route parsing and the empty-content recovery path. Reasoning models on
the Mantle Responses API (e.g. Grok) intermittently return empty content for the
short classification call; the router must retry once, then fall back to "full"
silently (no scary WARNING every turn).
"""

from typing import cast

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from pydantic import BaseModel

from mnemoai.client.agent.router import QueryRouter, is_trivial_query
from tests.assertions import require_instance, require_value


class TestIsTrivialQuery:
    """Trivial, signal-free queries should bypass the orchestrator.

    Regression: short conversational prompts ("can you do it?", "please do it")
    classified as 'full' were decomposed into a single subtask in the worker
    loop, which could surface a blank answer.
    """

    def test_short_chit_chat_is_trivial(self):
        for q in ["Can you do it?", "Please do it", "what do you think?", "go ahead"]:
            assert is_trivial_query(q) is True, q

    def test_empty_is_trivial(self):
        assert is_trivial_query("") is True
        assert is_trivial_query("   ") is True

    def test_substantial_query_not_trivial(self):
        q = "Refactor the auth module to use JWT and update all the tests accordingly"
        assert is_trivial_query(q) is False

    def test_content_signal_overrides_shortness(self):
        # A short query is NOT trivial if it carries a real content signal.
        assert is_trivial_query("read config.yaml") is False
        assert is_trivial_query("open https://x.com") is False
        assert is_trivial_query("./run.py") is False


class _StubModel:
    """Returns a queued sequence of contents, one per invoke()."""

    def __init__(self, contents):
        self._contents = list(contents)
        self.calls = 0
        self.callbacks = None

    def invoke(self, messages, config=None):
        self.calls += 1
        content = self._contents.pop(0) if self._contents else ""
        return AIMessage(content=content)


def _router(contents):
    return QueryRouter(cast(BaseChatModel, _StubModel(contents)))


class TestParseRoute:
    def test_valid_route(self):
        r = _router([])
        assert r._parse_route("code") == "code"

    def test_strips_quotes_and_whitespace(self):
        r = _router([])
        assert r._parse_route("  'simple_qa'.  ") == "simple_qa"

    def test_strips_thinking_tags(self):
        r = _router([])
        assert r._parse_route("<think>hmm</think>research") == "research"

    def test_responses_content_blocks(self):
        r = _router([])
        content = [
            {"type": "reasoning", "summary": []},
            {"type": "text", "text": "full"},
        ]
        assert r._parse_route(content) == "full"

    def test_empty_returns_empty_string(self):
        r = _router([])
        assert r._parse_route("") == ""
        assert r._parse_route([]) == ""

    def test_unknown_returns_empty_string(self):
        r = _router([])
        assert r._parse_route("banana") == ""


class TestClassifyRecovery:
    def test_retries_once_on_empty_then_succeeds(self):
        # First call empty (transient null), second returns a valid route.
        r = _router(["", "code"])
        assert r.classify("edit a file") == "code"
        assert require_instance(r.model, _StubModel).calls == 2

    def test_falls_back_to_full_after_two_empties(self):
        r = _router(["", ""])
        assert r.classify("anything") == "full"
        assert require_instance(r.model, _StubModel).calls == 2

    def test_no_retry_when_first_succeeds(self):
        r = _router(["research"])
        assert r.classify("search the web") == "research"
        assert require_instance(r.model, _StubModel).calls == 1


class _CopyableStubModel(BaseModel):
    """A stub the router can twin: pydantic, with a scalar `reasoning` toggle.

    `contents`/`calls` are shared mutable lists, so the shallow copy the router
    makes still reports back here — each call records which object ran it.
    """

    model_config = {"arbitrary_types_allowed": True}

    reasoning: bool = True
    callbacks: object = None
    contents: list = []
    calls: list = []

    def invoke(self, messages, config=None):
        content = self.contents.pop(0) if self.contents else ""
        self.calls.append({"on": id(self), "reasoning": self.reasoning})
        return AIMessage(content=content)


class TestClassifyDoesNotMutateTheSharedModel:
    """Classification runs on the same model object the agent streams with.

    So it must not classify ON that object: disabling reasoning in place was
    visible to a concurrent turn, and on the scalar-attribute providers two
    interleaved restores could leave reasoning off for the whole session. A
    save/restore pair looks identical once the call is over — which is why these
    assert on the object the call actually ran on, not just the state afterwards.
    """

    def test_classification_runs_on_a_twin_not_the_shared_model(self):
        model = _CopyableStubModel(reasoning=True, contents=["code"], calls=[])
        r = QueryRouter(cast(BaseChatModel, model))
        assert r.classify("edit a file") == "code"
        assert len(model.calls) == 1
        assert model.calls[0]["on"] != id(model)  # never the shared object
        assert model.calls[0]["reasoning"] is False  # but reasoning was off
        assert model.reasoning is True

    def test_callbacks_on_the_shared_model_are_left_alone(self):
        sentinel = object()
        model = _CopyableStubModel(callbacks=sentinel, contents=["code"], calls=[])
        QueryRouter(cast(BaseChatModel, model)).classify("edit a file")
        assert model.callbacks is sentinel

    def test_the_retry_also_stays_off_the_shared_model(self):
        # The empty-content retry is a second invoke: it must reuse the twin
        # rather than fall back to the shared model.
        model = _CopyableStubModel(reasoning=True, contents=["", "code"], calls=[])
        assert QueryRouter(cast(BaseChatModel, model)).classify("edit a file") == "code"
        assert [c["on"] != id(model) for c in model.calls] == [True, True]

    def test_an_uncopyable_model_still_classifies_in_place(self):
        # The fallback path: a model that can't be twinned must keep working.
        r = _router(["research"])
        assert r.classify("search the web") == "research"


class TestFastRoute:
    """Deterministic heuristic fast-path: routes obvious cases with no LLM call."""

    def test_greeting_is_simple_qa(self):
        r = _router([])
        assert r.fast_route("hello") == "simple_qa"
        assert r.fast_route("thanks!") == "simple_qa"
        assert r.fast_route("good morning") == "simple_qa"

    def test_single_signal_routes(self):
        r = _router([])
        assert r.fast_route("Read main.py") == "code"
        assert r.fast_route("fix src/auth.py please") == "code"
        assert r.fast_route("summarize report.pdf") == "knowledge"
        assert r.fast_route("what's in data.csv") == "knowledge"
        assert r.fast_route("what's in screenshot.png?") == "knowledge"
        assert r.fast_route("read https://example.com") == "research"

    def test_multiple_signals_go_full_never_underbind(self):
        r = _router([])
        # image extension + a path = 2 signals -> full (binds everything,
        # incl. describe_image). The original bug was UNDER-binding here.
        assert r.fast_route("/Users/x/a.png what's in it?") == "full"
        assert r.fast_route("read config.yaml and fetch https://api.x.com") == "full"

    def test_no_signal_defers_to_llm(self):
        r = _router([])
        assert r.fast_route("explain recursion to me") is None
        assert r.fast_route("what is the capital of France") is None
        assert r.fast_route("") is None

    def test_classify_uses_fast_path_without_llm_call(self):
        # An obvious query must NOT spend an LLM round-trip.
        r = _router(["should-not-be-used"])
        assert r.classify("Read main.py") == "code"
        assert require_instance(r.model, _StubModel).calls == 0

    def test_classify_with_context_skips_fast_path(self):
        # With conversation context (a follow-up), defer to the LLM so it can
        # disambiguate using that context.
        r = _router(["code"])
        assert r.classify("Read main.py", conversation_context="prior turn") == "code"
        assert require_instance(r.model, _StubModel).calls == 1


class TestResearchRouteHasRetrieval:
    """web_crawler ingests a large page into RAG rather than returning it inline,
    so the research route MUST also bind the RAG retrieval tools — otherwise the
    model gets a "content ingested" pointer it can't follow (regression guard)."""

    def test_research_route_binds_rag_retrieval(self):
        from mnemoai.client.agent.router import ROUTE_TOOLS

        research = set(require_value(ROUTE_TOOLS["research"]))
        assert "web_crawler" in research
        # The crawler's ingest path is only useful if retrieval is reachable here.
        assert "search_in_documents" in research
        assert "list_documents" in research

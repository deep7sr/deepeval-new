from deepeval_guardrail.context import (
    build_request_context,
    extract_context_from_messages,
    extract_context_from_metadata,
    extract_user_input,
)
from deepeval_guardrail.settings import GuardrailSettings

SETTINGS = GuardrailSettings.from_kwargs({})


def test_metadata_context_list():
    data = {"metadata": {"retrieval_context": ["doc one", "doc two"]}}
    assert extract_context_from_metadata(data, SETTINGS.context_metadata_keys) == [
        "doc one",
        "doc two",
    ]


def test_metadata_context_from_top_level_extra_body():
    data = {"retrieval_context": "a single document"}
    assert extract_context_from_metadata(data, SETTINGS.context_metadata_keys) == [
        "a single document"
    ]


def test_metadata_context_from_litellm_metadata_and_dict_docs():
    data = {"litellm_metadata": {"documents": [{"text": "first"}, {"content": "second"}]}}
    assert extract_context_from_metadata(data, SETTINGS.context_metadata_keys) == [
        "first",
        "second",
    ]


def test_metadata_context_ignores_empty_values():
    data = {"metadata": {"retrieval_context": ["", "   "]}, "context": ["real doc"]}
    assert extract_context_from_metadata(data, SETTINGS.context_metadata_keys) == ["real doc"]


def test_tag_extraction_handles_numbered_tags():
    messages = [
        {
            "role": "system",
            "content": (
                "Use the sources.\n"
                "<document_1>Revenue was 12M in Q3.</document_1>\n"
                "<document_2>Headcount was 340.</document_2>"
            ),
        },
        {"role": "user", "content": "What was revenue?"},
    ]
    assert extract_context_from_messages(messages, SETTINGS.context_tags) == [
        "Revenue was 12M in Q3.",
        "Headcount was 340.",
    ]


def test_tag_extraction_skips_assistant_turns():
    """An assistant echoing a context tag must not become ground truth."""
    messages = [
        {"role": "user", "content": "<context>true fact</context> question?"},
        {"role": "assistant", "content": "<context>hallucinated fact</context>"},
    ]
    assert extract_context_from_messages(messages, SETTINGS.context_tags) == ["true fact"]


def test_tag_extraction_handles_multipart_content():
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "<context>part one</context>"},
                {"type": "text", "text": "and the question"},
            ],
        }
    ]
    assert extract_context_from_messages(messages, SETTINGS.context_tags) == ["part one"]


def test_user_input_strips_context_blocks():
    messages = [
        {"role": "user", "content": "<context>huge doc</context>\nWhat was revenue?"},
    ]
    assert extract_user_input(messages, SETTINGS.context_tags) == "What was revenue?"


def test_user_input_takes_the_last_user_turn():
    messages = [
        {"role": "user", "content": "first question"},
        {"role": "assistant", "content": "answer"},
        {"role": "user", "content": "second question"},
    ]
    assert extract_user_input(messages, SETTINGS.context_tags) == "second question"


def test_build_request_context_prefers_metadata_over_tags():
    data = {
        "metadata": {"retrieval_context": ["authoritative doc"]},
        "messages": [{"role": "user", "content": "<context>tagged doc</context> q?"}],
    }
    context = build_request_context(data, SETTINGS)
    assert context.retrieval_context == ["authoritative doc"]
    assert context.source == "metadata"


def test_build_request_context_falls_back_to_tags():
    data = {"messages": [{"role": "user", "content": "<context>tagged doc</context> q?"}]}
    context = build_request_context(data, SETTINGS)
    assert context.retrieval_context == ["tagged doc"]
    assert context.source == "tags"


def test_build_request_context_reports_no_context():
    data = {"messages": [{"role": "user", "content": "just a chat message"}]}
    context = build_request_context(data, SETTINGS)
    assert context.retrieval_context == []
    assert context.source == "none"
    assert context.has_context is False


def test_tag_extraction_disabled_by_settings():
    settings = GuardrailSettings.from_kwargs({"extract_context_from_messages": False})
    data = {"messages": [{"role": "user", "content": "<context>tagged doc</context>"}]}
    assert build_request_context(data, settings).retrieval_context == []

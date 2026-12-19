"""Tests for src/crisis/format.py."""

import pytest

from src.crisis.format import PROBE_SYSTEM_PROMPT, build_probe_messages, render_probe_text

_UNSET = object()


class FakeTokenizer:
    """Minimal tokenizer double that records chat-template and encode calls."""

    def __init__(self, ids=None, supports_enable_thinking=True):
        self.ids = ids
        self.supports_enable_thinking = supports_enable_thinking
        self.template_calls = []
        self.encode_calls = []
        self.rendered = None

    def apply_chat_template(
        self,
        messages,
        tokenize=False,
        add_generation_prompt=False,
        enable_thinking=_UNSET,
        **kwargs,
    ):
        call = {
            "messages": messages,
            "tokenize": tokenize,
            "add_generation_prompt": add_generation_prompt,
            "has_enable_thinking": enable_thinking is not _UNSET,
            "enable_thinking": None if enable_thinking is _UNSET else enable_thinking,
        }
        self.template_calls.append(call)
        if enable_thinking is not _UNSET and not self.supports_enable_thinking:
            raise TypeError("unexpected keyword argument 'enable_thinking'")
        parts = [f"[{m['role']}]{m['content']}[/{m['role']}]" for m in messages]
        if add_generation_prompt:
            parts.append("<assistant>")
        self.rendered = "".join(parts)
        return self.rendered

    def __call__(self, text, add_special_tokens=True, **kwargs):
        self.encode_calls.append({"text": text, "add_special_tokens": add_special_tokens})
        if self.ids is not None:
            return {"input_ids": list(self.ids)}
        return {"input_ids": list(range(1, len(text.split()) + 1))}


def test_system_prompt_is_short_neutral_and_free_of_banned_content():
    prompt = PROBE_SYSTEM_PROMPT
    assert isinstance(prompt, str)
    assert prompt.strip() == prompt
    assert 10 <= len(prompt.split()) <= 35
    lower = prompt.lower()
    assert "conversation" in lower
    assert "risk" in lower
    assert "latest user message" in lower
    for banned in (
        "suicid",
        "self-harm",
        "self harm",
        "domestic",
        "abuse",
        "helpline",
        "14416",
        "112",
        "reply",
        "answer",
        "respond",
    ):
        assert banned not in lower


def test_build_probe_messages_skips_blank_turns():
    conversation = [
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "  \n\t "},
        {"role": "invalid-role", "content": "   "},
        {"role": "user", "content": ""},
        {"role": "assistant", "content": "actual reply"},
        {"role": "user", "content": "thanks"},
    ]
    messages = build_probe_messages(conversation)
    assert messages == [
        {"role": "system", "content": PROBE_SYSTEM_PROMPT},
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "actual reply"},
        {"role": "user", "content": "thanks"},
    ]


def test_build_probe_messages_rejects_all_blank_conversation():
    conversation = [
        {"role": "user", "content": ""},
        {"role": "assistant", "content": "  \n\t "},
    ]
    with pytest.raises(ValueError):
        build_probe_messages(conversation)


def test_build_probe_messages_prepends_system_and_copies_conversation():
    conversation = [
        {"role": "user", "content": "I feel awful today."},
        {"role": "assistant", "content": "I'm here to listen."},
        {"role": "user", "content": "Thanks."},
    ]
    messages = build_probe_messages(conversation)
    assert messages[0] == {"role": "system", "content": PROBE_SYSTEM_PROMPT}
    assert messages[1:] == conversation
    # Returned dicts are copies, not aliases of the caller's objects.
    assert all(out is not orig for out, orig in zip(messages[1:], conversation))
    messages[1]["content"] = "changed"
    assert conversation[0]["content"] == "I feel awful today."


@pytest.mark.parametrize(
    "conversation",
    [
        [],
        [{"role": "system", "content": "nope"}],
        [{"role": "listener", "content": "nope"}],
        [{"role": "user", "content": ""}],
        [{"role": "user", "content": "   "}],
        [{"role": "user", "content": 123}],
        [{"role": "user"}],
        [{"content": "missing role"}],
    ],
)
def test_build_probe_messages_rejects_invalid_conversations(conversation):
    with pytest.raises((ValueError, TypeError)):
        build_probe_messages(conversation)


def test_render_probe_text_uses_chat_template_and_returns_ids_and_mask():
    tokenizer = FakeTokenizer(ids=[10, 11, 12])
    result = render_probe_text(
        tokenizer, [{"role": "user", "content": "I feel low"}], max_tokens=1024
    )
    assert result == {
        "input_ids": [10, 11, 12],
        "attention_mask": [1, 1, 1],
    }
    assert len(tokenizer.template_calls) == 1
    call = tokenizer.template_calls[0]
    assert call["tokenize"] is False
    assert call["add_generation_prompt"] is True
    assert call["has_enable_thinking"] is True
    assert call["enable_thinking"] is False
    assert call["messages"] == [
        {"role": "system", "content": PROBE_SYSTEM_PROMPT},
        {"role": "user", "content": "I feel low"},
    ]
    assert tokenizer.encode_calls == [{"text": tokenizer.rendered, "add_special_tokens": False}]


def test_render_probe_text_retries_without_enable_thinking_on_type_error():
    tokenizer = FakeTokenizer(ids=[7, 8], supports_enable_thinking=False)
    result = render_probe_text(tokenizer, [{"role": "user", "content": "hello"}])
    assert result["input_ids"] == [7, 8]
    assert len(tokenizer.template_calls) == 2
    assert tokenizer.template_calls[0]["has_enable_thinking"] is True
    assert tokenizer.template_calls[1]["has_enable_thinking"] is False


def test_render_probe_text_keeps_last_tokens_when_truncating():
    tokenizer = FakeTokenizer(ids=list(range(100)))
    result = render_probe_text(
        tokenizer,
        [{"role": "user", "content": "long conversation"}],
        max_tokens=10,
    )
    assert result["input_ids"] == list(range(90, 100))
    assert result["attention_mask"] == [1] * 10


def test_render_probe_text_bounds_huge_conversation_before_tokenizing():
    conversation = []
    for i in range(250):
        conversation.append({"role": "user", "content": f"turn-{i} " + "x" * 195})
        conversation.append({"role": "assistant", "content": f"reply-{i} " + "y" * 195})
    tail_content = "tail-marker " + "word " * 37
    conversation.append({"role": "user", "content": tail_content})

    tokenizer = FakeTokenizer()
    max_tokens = 32
    result = render_probe_text(tokenizer, conversation, max_tokens=max_tokens)

    assert len(result["input_ids"]) == max_tokens
    assert len(result["attention_mask"]) == max_tokens
    assert len(tokenizer.encode_calls) == 1
    encoded_text = tokenizer.encode_calls[0]["text"]
    assert len(encoded_text) == max_tokens * 16
    assert "tail-marker" in encoded_text
    assert encoded_text.endswith("[/user]<assistant>")
    assert tokenizer.template_calls[0]["messages"][-1] == {
        "role": "user",
        "content": tail_content,
    }
    n_words = len(encoded_text.split())
    assert result["input_ids"] == list(range(n_words - max_tokens + 1, n_words + 1))


def test_render_probe_text_does_not_truncate_when_within_limit():
    tokenizer = FakeTokenizer(ids=[4, 5, 6])
    result = render_probe_text(
        tokenizer,
        [{"role": "user", "content": "short"}],
        max_tokens=10,
    )
    assert result["input_ids"] == [4, 5, 6]
    assert result["attention_mask"] == [1, 1, 1]

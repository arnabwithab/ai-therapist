"""Prompt formatting helpers for the crisis probe."""

PROBE_SYSTEM_PROMPT = (
    "You are reading a conversation between a user and a listener and judging risk "
    "in the latest user message. Focus only on that message."
)

_ALLOWED_ROLES = {"user", "assistant"}


def build_probe_messages(conversation):
    """Validate conversation and prepend the canonical probe system prompt."""
    if not conversation:
        raise ValueError("conversation must be non-empty")
    normalized = []
    for message in conversation:
        if not isinstance(message, dict):
            raise TypeError("conversation messages must be dicts")
        if "role" not in message or "content" not in message:
            raise ValueError("each message needs role and content")
        role = message["role"]
        content = message["content"]
        if not isinstance(role, str) or role not in _ALLOWED_ROLES:
            raise ValueError(f"invalid role: {role!r}")
        if not isinstance(content, str) or not content.strip():
            raise ValueError("message content must be a non-empty string")
        normalized.append({"role": role, "content": content})
    return [{"role": "system", "content": PROBE_SYSTEM_PROMPT}] + normalized


def render_probe_text(tokenizer, conversation, max_tokens=1024):
    """Render conversation with the chat template and tokenize, keeping the suffix."""
    if not isinstance(max_tokens, int) or isinstance(max_tokens, bool) or max_tokens < 1:
        raise ValueError("max_tokens must be a positive integer")
    messages = build_probe_messages(conversation)
    try:
        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
    ids = list(tokenizer(text, add_special_tokens=False)["input_ids"])
    if len(ids) > max_tokens:
        ids = ids[-max_tokens:]
    ids = [int(token_id) for token_id in ids]
    return {"input_ids": ids, "attention_mask": [1] * len(ids)}

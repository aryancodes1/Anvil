from anvil.messages import Message, ToolCall, Usage


def test_message_round_trip():
    m = Message("assistant", "hi", tool_calls=[ToolCall("1", "bash", {"command": "ls"})],
                raw=[{"type": "text", "text": "hi"}], provider="anthropic")
    assert Message.from_dict(m.to_dict()) == m


def test_usage_add_and_context_tokens():
    u = Usage(1, 2, 3, 4)
    u.add(Usage(10, 20, 30, 40))
    assert (u.input_tokens, u.output_tokens, u.cache_read_tokens, u.cache_write_tokens) == (11, 22, 33, 44)
    assert u.context_tokens == 11 + 33 + 44

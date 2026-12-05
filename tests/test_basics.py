from agentcall.config import _merge, load_config
from agentcall.talker.llm import build_messages


def test_config_loads_and_has_core_sections():
    cfg = load_config()
    for key in ("stt", "talker", "tts", "vad", "turn", "memory"):
        assert key in cfg


def test_merge_is_deep():
    assert _merge({"a": {"x": 1, "y": 2}}, {"a": {"y": 3}}) == {"a": {"x": 1, "y": 3}}


def _chat(n_pairs):
    out = []
    for i in range(n_pairs):
        out += [{"role": "user", "content": f"u{i}"}, {"role": "assistant", "content": f"a{i}"}]
    return out


def test_build_messages_merges_and_filters():
    raw = [
        {"role": "system", "content": "ignored"},
        {"role": "user", "content": "hello"},
        {"role": "user", "content": [{"type": "text", "text": "there"}]},
        {"role": "assistant", "content": ""},
        {"role": "assistant", "content": "hi"},
    ]
    msgs = build_messages(raw, "SYS", 24)
    assert msgs == [
        {"role": "system", "content": "SYS"},
        {"role": "user", "content": "hello there"},
        {"role": "assistant", "content": "hi"},
    ]


def test_history_trim_keeps_prefix_stable_between_jumps():
    max_hist = 8
    firsts = []
    for n in range(1, 15):
        msgs = build_messages(_chat(n) + [{"role": "user", "content": "now"}], "S", max_hist)
        assert msgs[1]["role"] == "user"
        assert len(msgs) - 1 <= max_hist
        firsts.append(msgs[1]["content"])
    # The first kept message changes only every few turns (block trimming), not every turn.
    changes = sum(1 for a, b in zip(firsts, firsts[1:], strict=False) if a != b)
    assert changes <= len(firsts) // 2

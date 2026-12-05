"""IncrementalPrompt logic with a fake template that, like Qwen's, renders the reply
being generated differently from older replies."""

from agentcall.talker.llm import IncrementalPrompt


class FakeTalker:
    def format_prompt(self, messages):
        out = ""
        for m in messages:
            out += f"<|{m['role']}|>{m['content']}<|end|>\n"
        return out + "<|assistant|><think></think>"

    def decode(self, ids):
        return self.cached_text


def _prompter(cached_text, last_msgs, reply):
    t = FakeTalker()
    t.cached_text = cached_text
    p = IncrementalPrompt(t)
    p.cache.token_ids = [1, 2, 3]
    p.commit(last_msgs, reply)
    return p


SYS = {"role": "system", "content": "S"}
U1 = {"role": "user", "content": "hi"}


def test_appends_new_turn_to_cached_text():
    cached = "<|system|>S<|end|>\n<|user|>hi<|end|>\n<|assistant|><think></think>Hello!"
    p = _prompter(cached, [SYS, U1], "Hello!")
    msgs = [SYS, U1, {"role": "assistant", "content": "Hello"}, {"role": "user", "content": "yo"}]
    prompt, inc = p.build(msgs)
    assert inc
    assert prompt == cached + "<|end|>\n<|user|>yo<|end|>\n<|assistant|><think></think>"


def test_merged_users_and_partial_reply_still_incremental():
    cached = "<|system|>S<|end|>\n<|user|>hi<|end|>\n<|assistant|><think></think>Hello!"
    p = _prompter(cached, [SYS, U1], "Hello!")
    msgs = [
        SYS,
        U1,
        {"role": "assistant", "content": "Hello!"},
        {"role": "user", "content": "tell me a story"},
        {"role": "assistant", "content": "Once upon"},  # interrupted, partly spoken
        {"role": "user", "content": "stop. a joke"},
    ]
    prompt, inc = p.build(msgs)
    assert inc and prompt.startswith(cached)
    assert prompt.endswith(
        "<|assistant|>Once upon<|end|>\n<|user|>stop. a joke<|end|>\n<|assistant|><think></think>"
    )


def test_changed_history_falls_back_to_full_render():
    cached = "anything"
    p = _prompter(cached, [SYS, U1], "Hello!")
    msgs = [
        SYS,
        {"role": "user", "content": "different"},
        {"role": "assistant", "content": "x"},
        {"role": "user", "content": "y"},
    ]
    prompt, inc = p.build(msgs)
    assert not inc and prompt.startswith("<|system|>S")

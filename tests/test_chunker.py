from agentcall.audio.chunker import FirstClauseAggregator


async def _run(agg, tokens):
    out = []
    for t in tokens:
        async for a in agg.aggregate(t):
            out.append(a.text)
    rest = await agg.flush()
    if rest and rest.text:
        out.append(rest.text)
    return out


async def test_first_clause_is_emitted_early_then_sentences():
    agg = FirstClauseAggregator()
    text = (
        "Well, the sky looks blue because of Rayleigh scattering, mostly. It scatters blue light."
    )
    out = await _run(agg, [w + " " for w in text.split()])
    assert out[0] == "Well, the sky looks blue because of Rayleigh scattering,"
    assert out[1] == "mostly."
    assert out[-1] == "It scatters blue light."


async def test_short_reply_unchanged_and_state_resets_between_replies():
    agg = FirstClauseAggregator()
    assert await _run(agg, ["Yes", ", ", "I", " can."]) == ["Yes, I can."]
    out = await _run(agg, ["One two three four five six seven eight nine ten eleven twelve."])
    assert out[0] == "One two three four five six seven eight nine ten"

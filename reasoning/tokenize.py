"""One full-text tokenization, with exact task-provided character boundaries."""

from bisect import bisect_left


def encode_record(record, tokenizer, render):
    prompt, bodies, answer = render(record)
    if not prompt.endswith("\n"):
        prompt += "\n"
    text = prompt + "".join(body + "\n" for body in bodies) + answer
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    ids, offsets = list(encoded["input_ids"]), [
        tuple(x) for x in encoded["offset_mapping"]
    ]
    # Query actual special-token processing; tokenizer classes expose no common
    # add_bos_token attribute. Our three tokenizers prepend either BOS or nothing.
    bos = tokenizer("", add_special_tokens=True)["input_ids"]
    if bos not in ([], [tokenizer.bos_token_id]):
        raise ValueError("expected only an optional native BOS before the text")
    if bos:
        ids = bos + ids
        offsets = [(0, 0)] + offsets
    # EOS is an explicit supervised target, including for Gemma.
    ids.append(tokenizer.eos_token_id)
    offsets.append((len(text), len(text)))
    starts = [a for a, _ in offsets]

    def interval(start, end):
        a = bisect_left(starts, start, lo=len(bos))
        b = bisect_left(starts, end, lo=a)
        if a == b or offsets[a][0] != start or offsets[b - 1][1] != end:
            raise ValueError(
                f'{record["id"]}: token crosses text boundary [{start},{end})'
            )
        return [a, b]

    # Prefix must match ordinary inference tokenization exactly.
    prefix = bos + tokenizer(prompt, add_special_tokens=False)["input_ids"]
    if ids[: len(prefix)] != prefix:
        raise ValueError(f'{record["id"]}: prompt tokens are not a prefix')
    step_spans, eligible = [], []
    cursor = len(prompt)
    special = set(tokenizer.all_special_ids)
    for body in bodies:
        line_end = cursor + len(body) + 1
        a, b = interval(cursor, line_end)
        step_spans.append([a, b])
        eligible.extend(i for i in range(a, b) if ids[i] not in special)
        cursor = line_end
    return dict(
        id=record["id"],
        input_ids=ids,
        prompt_length=len(prefix),
        step_spans=step_spans,
        eligible=eligible,
        length=len(ids),
    )


def features():
    from datasets import Features, List, Value

    ints = List(Value("int32"))
    return Features(
        dict(
            id=Value("string"),
            input_ids=ints,
            prompt_length=Value("int32"),
            step_spans=List(ints),
            eligible=ints,
            length=Value("int32"),
        )
    )


def mask_features():
    from datasets import Features, List, Value

    return Features(dict(id=Value("string"), masks=List(List(Value("int32")))))

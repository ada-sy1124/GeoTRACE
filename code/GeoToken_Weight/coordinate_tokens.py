"""Locate the parsed first/final coordinate segment without retokenizing the answer."""


def coordinate_exclusion(tokenizer, tokens, answer):
    decode = lambda ids: tokenizer.decode(
        ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    text = decode(tokens)
    coordinate = answer.get("coordinate_text")
    first = answer.get("coordinate_position") == "first"
    start = (text.find(coordinate) if first else text.rfind(coordinate)) if coordinate else -1
    if start < 0 or (not first and text[start+len(coordinate):].strip()):
        raise ValueError("Cannot align the parsed coordinate with the original TF tokens")
    end = start+len(coordinate)
    # Prefix decoding preserves SentencePiece spaces and byte-token boundaries.
    boundaries = [0]+[len(decode(tokens[:i])) for i in range(1, len(tokens)+1)]
    special = set(tokenizer.all_special_ids)
    excluded = [i for i, token in enumerate(tokens) if token not in special
                and boundaries[i] < end and boundaries[i+1] > start]
    return dict(exclude_coordinate_tokens=True, coordinate_text=coordinate,
                coordinate_char_span=[start, end], excluded_coordinate_positions=excluded,
                excluded_coordinate_tokens=[dict(position=i, token_id=tokens[i],
                    token=tokenizer.decode([tokens[i]])) for i in excluded],
                token_scope="non-special answer tokens outside the parsed coordinate segment",
                prefix_policy="original token IDs and prefixes unchanged; exclusion is scoring-only")

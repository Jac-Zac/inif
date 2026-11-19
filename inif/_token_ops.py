from __future__ import annotations

import re
from collections.abc import Callable

from inif.models import Sample, Sequence, TokenOrSeqRef
from inif.sequences import _remap_sample_positions

CompiledRegexTag = tuple[re.Pattern[str], str]
PredicateTag = tuple[Callable[[TokenOrSeqRef], bool], str]


def sample_has_sequence_refs(sample: Sample) -> bool:
    return any(tok.is_sequence_ref for tok in sample.tokens)


def compile_regex_tags(
    regex_tags: list[tuple[str | re.Pattern[str], str]],
) -> list[CompiledRegexTag]:
    """Compile regex patterns once before applying them to tokens."""
    return [
        (re.compile(pattern) if isinstance(pattern, str) else pattern, tag)
        for pattern, tag in regex_tags
    ]


def _regex_matches(
    token: TokenOrSeqRef, regex_tags: list[CompiledRegexTag]
) -> list[str]:
    # Sequence refs carry the target Sequence id in ``token.token``; matching a
    # regex against that string would tag spurious positions, so skip refs.
    if token.is_sequence_ref:
        return []
    text = token.token
    if text is None:
        return []
    return [tag for pattern, tag in regex_tags if pattern.search(text)]


def _predicate_matches(
    token: TokenOrSeqRef, predicate_tags: list[PredicateTag]
) -> list[str]:
    return [tag for predicate, tag in predicate_tags if predicate(token)]


def apply_regex_tags(
    sample: Sample,
    regex_tags: list[CompiledRegexTag],
    sequences: list[Sequence] | None = None,
) -> None:
    """Apply regex tags, materializing sequence refs only when needed."""
    _apply_tags(
        sample,
        [tag for _, tag in regex_tags],
        lambda token: _regex_matches(token, regex_tags),
        sequences,
    )


def apply_predicate_tags(
    sample: Sample,
    predicate_tags: list[PredicateTag],
    sequences: list[Sequence] | None = None,
) -> None:
    """Apply predicate tags, materializing sequence refs only when needed."""
    _apply_tags(
        sample,
        [tag for _, tag in predicate_tags],
        lambda token: _predicate_matches(token, predicate_tags),
        sequences,
    )


def _apply_tags(
    sample: Sample,
    tag_names: list[str],
    matches: Callable[[TokenOrSeqRef], list[str]],
    sequences: list[Sequence] | None,
) -> None:
    if not tag_names:
        return
    positions_by_tag: dict[str, list[int]] = {tag: [] for tag in tag_names}
    if not sequences or not sample_has_sequence_refs(sample):
        for pos, token in enumerate(sample.tokens):
            for tag in matches(token):
                positions_by_tag[tag].append(pos)
        for tag, positions in positions_by_tag.items():
            sample.annotate_positions(tag, positions)
        return

    seq_map = {seq.id: seq for seq in sequences}
    new_tokens: list[TokenOrSeqRef] = []
    old_to_new: list[tuple[int, int]] = []
    for token in sample.tokens:
        new_start = len(new_tokens)
        if token.is_sequence_ref:
            assert token.token in seq_map, f"Sequence '{token.token}' not found"
            seq = seq_map[token.token]
            materialize = any(matches(seq_token) for seq_token in seq.tokens)
            tokens = (
                [TokenOrSeqRef(id=t.id, token=t.token) for t in seq.tokens]
                if materialize
                else [token]
            )
        else:
            tokens = [token]
        for real_token in tokens:
            for tag in matches(real_token):
                positions_by_tag[tag].append(len(new_tokens))
            new_tokens.append(real_token)
        old_to_new.append((new_start, len(new_tokens)))

    _remap_sample_positions(sample, old_to_new)
    sample.tokens = new_tokens
    for tag, positions in positions_by_tag.items():
        sample.annotate_positions(tag, positions)

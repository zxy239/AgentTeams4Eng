"""Baseline-arm memory: one free-form notes file, appended each round, truncated oldest-first to a token cap.

Deliberately simple (it stands for a generic LLM agent's notes file): no structure and no validation beyond size.
Every append stores the full new text as an artifact and emits ``memory_written(kind=notes, id=notes)``.
"""
from __future__ import annotations

from ._base import commit, est_tokens, load_artifact, mem_config, versions

KIND = "notes"
NOTES_ID = "notes"
SEP = "\n\n"


def current_notes(run) -> str:
    v = versions(run.state, KIND, NOTES_ID)
    return load_artifact(run.artifacts, v[-1]["sha"], text=True) if v else ""


def truncate_oldest(text: str, token_cap: int) -> str:
    """Drop whole paragraphs from the start until the text fits; if one paragraph is still too long, keep its tail."""
    paras = [p for p in text.split(SEP) if p.strip()]
    while len(paras) > 1 and est_tokens(SEP.join(paras)) > token_cap:
        paras.pop(0)
    out = SEP.join(paras)
    if est_tokens(out) > token_cap:
        words = out.split()
        out = " ".join(words[len(words) - int(token_cap / 1.3):])
    return out


def append_notes(run, text: str, *, token_cap: int | None = None) -> str:
    """Append one entry (e.g. this round's reflections) and store the new full text. Returns the sha."""
    if not text or not text.strip():
        raise ValueError("empty notes entry")
    cap = token_cap if token_cap is not None else mem_config(run.state)["notes_token_cap"]
    prev = current_notes(run)
    new = truncate_oldest((prev + SEP if prev else "") + text.strip(), cap)
    v = versions(run.state, KIND, NOTES_ID)
    return commit(run, KIND, NOTES_ID, new, supersedes=v[-1]["sha"] if v else None)

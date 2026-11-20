"""Normalised text keys, identical to scripts/perfectblend/pb_compare.py (strict: lower-case, whitespace collapsed;
loose: letters and digits only)."""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from textutils import stable_hash  # noqa: E402

ALNUM = re.compile(r"[^a-z0-9]+")


def strict_key(t: str) -> int:
    return stable_hash(" ".join(str(t).lower().split()))


def loose_key(t: str) -> int:
    return stable_hash(ALNUM.sub("", str(t).lower()))

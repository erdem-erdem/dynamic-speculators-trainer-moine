"""Text helpers: normalization, stable hashing, language ID, parallel Qwen3 token counting."""
from __future__ import annotations

import hashlib
import re
import unicodedata
from multiprocessing import Pool

import numpy as np

from common import load_config, p

_WS = re.compile(r"\s+")


def clean_text(s) -> str:
    """NFC, remove null bytes, strip outer whitespace (inner formatting kept)."""
    if s is None or (isinstance(s, float) and np.isnan(s)):
        return ""
    s = unicodedata.normalize("NFC", str(s)).replace("\x00", "")
    return s.strip()


def norm_key(s: str) -> str:
    """Aggressive normalization for exact-dup keys: NFC, lowercase, collapse whitespace."""
    return _WS.sub(" ", unicodedata.normalize("NFC", s or "").lower()).strip()


def stable_hash(s: str) -> int:
    return int.from_bytes(hashlib.blake2b(s.encode("utf-8"), digest_size=8).digest(), "big")


def md5(s: str) -> str:
    return hashlib.md5(s.encode("utf-8")).hexdigest()


def snake(s: str) -> str:
    s = re.sub(r"[^0-9a-zA-Z]+", "_", str(s).strip().lower())
    return s.strip("_")


# ------------------------------------------------------------------ language ID
_CODE_BLOCK = re.compile(r"```.*?```", re.S)
_INLINE_CODE = re.compile(r"`[^`\n]*`")
_MATH = re.compile(r"\$\$.*?\$\$|\$[^$\n]*\$|\\\[.*?\\\]|\\\(.*?\\\)", re.S)
_CODEY_LINE = re.compile(r"^\s*([#/<{}\[\]();=]|def |class |import |from |return |for |if |\w+\s*=).*$", re.M)

_LID = None


def _lid():
    global _LID
    if _LID is None:
        import fasttext
        fasttext.FastText.eprint = lambda *a, **k: None
        _LID = fasttext.load_model(str(p(load_config()["lid_model"])))
    return _LID


def lid_text(s: str) -> str:
    """Strip code blocks, inline code, LaTeX math and code-looking lines before language ID."""
    s = _CODE_BLOCK.sub(" ", s)
    s = _MATH.sub(" ", s)
    s = _INLINE_CODE.sub(" ", s)
    s = _CODEY_LINE.sub(" ", s)
    return _WS.sub(" ", s).strip()


def english_conf(texts: list[str], min_chars: int) -> np.ndarray:
    """English probability per text; NaN when the stripped text is too short to judge."""
    m = _lid()
    out = np.full(len(texts), np.nan)
    for i, t in enumerate(texts):
        t = lid_text(t)[:2000]
        if len(t) < min_chars:
            continue
        labels = m.f.predict(t, 3, 0.0, "strict")  # [(prob, label), ...]
        out[i] = next((pr for pr, lab in labels if lab == "__label__en"), 0.0)
    return out


def _lid_chunk(args):
    texts, min_chars = args
    return english_conf(texts, min_chars)


def english_conf_parallel(texts: list[str], min_chars: int, workers: int) -> np.ndarray:
    if len(texts) < 20000:
        return english_conf(texts, min_chars)
    chunks = [texts[i:i + 5000] for i in range(0, len(texts), 5000)]
    with Pool(workers) as pool:
        res = pool.map(_lid_chunk, [(c, min_chars) for c in chunks])
    return np.concatenate(res)


# ------------------------------------------------------------------ tokens
_TOK = None


def _tok():
    global _TOK
    if _TOK is None:
        from transformers import AutoTokenizer
        _TOK = AutoTokenizer.from_pretrained(load_config()["tokenizer"])
    return _TOK


def _count_chunk(texts):
    tok = _tok()
    return [len(x) for x in tok(texts, add_special_tokens=False)["input_ids"]]


def _count_chat_chunk(msgs_list):
    tok = _tok()
    rendered = [tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in msgs_list]
    return [len(x) for x in tok(rendered, add_special_tokens=False)["input_ids"]]


def _par(fn, items, workers, chunk=2000):
    if not items:
        return []
    _tok()  # load once in the parent; forked workers inherit it (avoids ~35 s import per worker)
    chunks = [items[i:i + chunk] for i in range(0, len(items), chunk)]
    if len(chunks) == 1:
        return fn(chunks[0])
    with Pool(min(workers, len(chunks))) as pool:
        res = pool.map(fn, chunks)
    return [x for r in res for x in r]


def count_tokens(texts: list[str], workers: int = 32) -> list[int]:
    # cap very long texts to keep tokenization cheap (counts above ~60K chars are only informational)
    return _par(_count_chunk, [t[:200000] for t in texts], workers)


def count_chat_tokens(messages: list[list[dict]], workers: int = 32) -> list[int]:
    return _par(_count_chat_chunk, messages, workers)


# ------------------------------------------------------------------ script filter (replaces language ID, user 2026-11-18)
# Removed scripts: CJK (+kana, fullwidth), Hangul, Arabic (+Persian/Urdu), Hebrew, Indic (Devanagari..Sinhala), Thai, Lao.
REMOVED_SCRIPTS_RX = re.compile(
    "[぀-ヿ㐀-䶿一-鿿豈-﫿ｦ-ﾟ"   # CJK, kana
    "가-힯ᄀ-ᇿ㄰-㆏"                              # Hangul
    "؀-ۿݐ-ݿࢠ-ࣿﭐ-﷿ﹰ-﻿"   # Arabic
    "֐-׿"                                                         # Hebrew
    "ऀ-෿"                                                         # Indic
    "฀-໿]")                                                       # Thai, Lao
_GREEK_CYR = re.compile("[Ͱ-Ͽἀ-῿Ѐ-ԯ]")
_LATIN = re.compile("[A-Za-zÀ-ɏḀ-ỿ]")


def has_removed_script(s: str) -> bool:
    return bool(REMOVED_SCRIPTS_RX.search(s or ""))


def foreign_letter_share(s: str) -> float:
    """Share of Greek/Cyrillic letters among Latin+Greek+Cyrillic letters (code blocks and math stripped)."""
    t = _MATH.sub(" ", _CODE_BLOCK.sub(" ", s or ""))
    g = len(_GREEK_CYR.findall(t))
    lat = len(_LATIN.findall(t))
    return g / (g + lat) if (g + lat) else 0.0

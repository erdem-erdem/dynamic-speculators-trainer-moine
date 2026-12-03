"""WINPROBE shared code (2026-12-03): row selection, windows, text spans, pooling and metrics M1-M7.

Design: dflash_port/winprobe/PLAN.md. Everything here is CPU/numpy except `pool_windows` (torch, any device).
"""

from __future__ import annotations

import codecs
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
PILOT = ROOT / "output/dflash-lora/longhorizon/pilot_nemotron"
OUT = ROOT / "output/dflash-lora/winprobe"
TARGET = ROOT / "models/qwen3-8b"

SEED = 20261203
CATS = ("math", "code", "stem", "chat")
PER_CAT = 200
THINK_END = 151668  # </think>
LENGTHS = (512, 1024, 2048)
PLACES = ("end", "think", "rand1", "rand2")
PREV = {"end-prev": "end", "think-prev": "think"}
PAIRS = (("end", "end-prev"), ("think", "think-prev"), ("rand1", "rand2"))
TARGET_LAYERS = (2, 10, 18, 26, 34, 36)  # decoder-layer outputs (store ids); 2..34 = drafter aux layers
AUX = (2, 10, 18, 26, 34)


# ----------------------------------------------------------------------------------------------- rows and windows
def load_pilot(gen: Path = PILOT) -> pd.DataFrame:
    prompts = pd.read_parquet(gen / "prompts.parquet")
    resp = pd.concat([pd.read_parquet(p, columns=["id", "token_ids", "finish_reason"])
                      for p in sorted(gen.glob("responses_shard*.parquet"))])
    return prompts.merge(resp, on="id").sort_values("id").reset_index(drop=True)


def select_rows(df: pd.DataFrame, per: int = PER_CAT, seed: int = SEED) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Dedupe by prompt tokens (keep the lowest id), then `per` rows per category -> (probe, train).

    Duplicates beyond the kept row are dropped from both sets, so probe and train share no prompt.
    """
    df = df.sort_values("id").reset_index(drop=True)
    key = df.prompt_token_ids.map(lambda x: zlib.crc32(np.asarray(x, dtype=np.int64).tobytes()))
    full = df.prompt_token_ids.map(lambda x: tuple(int(v) for v in x))
    dd = df[~pd.Series(list(zip(key, full))).duplicated().to_numpy()].reset_index(drop=True)
    rng = np.random.default_rng(seed)
    picks = []
    for c in CATS:
        idx = np.flatnonzero(dd.category.to_numpy() == c)
        if len(idx) < per:
            raise ValueError(f"category {c}: {len(idx)} rows < {per}")
        picks.append(np.sort(rng.choice(idx, per, replace=False)))
    probe_mask = np.zeros(len(dd), bool)
    probe_mask[np.concatenate(picks)] = True
    return dd[probe_mask].reset_index(drop=True), dd[~probe_mask].reset_index(drop=True)


def think_end(answer_ids) -> int | None:
    """Answer position just after `</think>` (window end for the `think` place), None when absent."""
    a = np.asarray(answer_ids)
    hit = np.flatnonzero(a == THINK_END)
    return int(hit[0]) + 1 if len(hit) else None


def row_rng(row_id: str) -> np.random.Generator:
    return np.random.default_rng([SEED, zlib.crc32(str(row_id).encode())])


def make_windows(row_id: str, L: int, t_end: int | None, lengths=LENGTHS) -> list[dict]:
    """All windows of one answer of length L. A window ending at e with length k covers [max(0, e-k), e).

    Places end / think / rand1 / rand2 share their end across lengths (nested windows). Random ends are drawn from
    [min(L, max(lengths)), L]. `*-prev` windows end where the k-window of their place starts (e - k).
    """
    rng = row_rng(row_id)
    lo = min(L, max(lengths))
    ends = {"end": L, "think": t_end, "rand1": int(rng.integers(lo, L + 1)), "rand2": int(rng.integers(lo, L + 1))}
    out = []
    for k in lengths:
        for place, e in ends.items():
            if e is None or e <= 0:
                continue
            s = max(0, e - k)
            out.append({"id": row_id, "place": place, "k": k, "start": s, "end": e, "short": e - s < k})
        for place, base in PREV.items():
            e0 = ends[base]
            if e0 is None or e0 - k <= 0:
                continue
            e = e0 - k
            s = max(0, e - k)
            out.append({"id": row_id, "place": place, "k": k, "start": s, "end": e, "short": e - s < k})
    return out


def window_table(rows: pd.DataFrame) -> pd.DataFrame:
    recs = []
    for r in rows.itertuples(index=False):
        recs += make_windows(r.id, len(r.token_ids), think_end(r.token_ids))
    w = pd.DataFrame(recs)
    w["key"] = w.place + "/" + w.k.astype(str)
    return w


def window_keys(lengths=LENGTHS) -> list[str]:
    """Fixed order of window keys stored per row in the feature arrays."""
    return [f"{p}/{k}" for k in lengths for p in (*PLACES, *PREV)]


def pair_valid(a: dict | pd.Series | None, b: dict | pd.Series | None) -> bool:
    """Retrieval pair rule: both windows exist, both full length, no overlap."""
    if a is None or b is None:
        return False
    if a["short"] or b["short"]:
        return False
    return a["end"] <= b["start"] or b["end"] <= a["start"]


# ----------------------------------------------------------------------------------------------- text spans
def bytes_to_unicode() -> dict[int, str]:
    """GPT-2 byte -> printable unicode map used by byte-level BPE vocabularies (Qwen's included)."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, map(chr, cs)))


def byte_level_decoder(tokenizer):
    """Per-token bytes for a GPT-2 style byte-level BPE tokenizer (Qwen). Added tokens map to their literal text."""
    inv = {v: k for k, v in bytes_to_unicode().items()}
    added = {int(i) for i in tokenizer.added_tokens_decoder}

    def token_bytes(tid: int) -> bytes:
        s = tokenizer.convert_ids_to_tokens(int(tid))
        if int(tid) in added:
            return s.encode("utf-8")
        return bytes(inv[ch] for ch in s)

    return token_bytes


def text_with_offsets(ids, token_bytes) -> tuple[str, np.ndarray]:
    """Decode ids to text with an incremental UTF-8 decoder; offsets[i] = number of chars before token i.

    A token boundary inside a multi-byte character snaps to the character's start. offsets has len(ids) + 1 entries.
    """
    dec = codecs.getincrementaldecoder("utf-8")(errors="replace")
    parts, off, n = [], np.zeros(len(ids) + 1, np.int64), 0
    for i, t in enumerate(ids):
        s = dec.decode(token_bytes(t))
        parts.append(s)
        n += len(s)
        off[i + 1] = n
    tail = dec.decode(b"", final=True)
    parts.append(tail)
    off[-1] = n + len(tail)
    return "".join(parts), off


def tokens_in_span(offsets: np.ndarray, cs: int, ce: int, special: np.ndarray | None = None) -> np.ndarray:
    """Indices of encoder tokens whose character span lies inside [cs, ce) (non-empty, non-special)."""
    st, en = offsets[:, 0], offsets[:, 1]
    keep = (st >= cs) & (en <= ce) & (en > st)
    if special is not None:
        keep &= ~special.astype(bool)
    return np.flatnonzero(keep)


# ----------------------------------------------------------------------------------------------- pooling
def pool_windows(states, offset: int, windows: list[tuple[int, int]]):
    """states [T, ...] (torch); windows in answer coordinates, shifted by `offset` (prompt length).

    Returns (mean [W, ...], last [W, ...]) in float32.
    """
    import torch

    means, lasts = [], []
    for s, e in windows:
        seg = states[offset + s: offset + e].float()
        means.append(seg.mean(0))
        lasts.append(seg[-1])
    return torch.stack(means), torch.stack(lasts)


# ----------------------------------------------------------------------------------------------- metrics
def standardize_fit(blocks: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mean / std per dimension over all rows of all blocks (NaN rows ignored); keep = dims with std > 0."""
    X = np.concatenate([b[~np.isnan(b).any(1)] for b in blocks]).astype(np.float64)
    mu, sd = X.mean(0), X.std(0)
    keep = sd > 1e-8 * max(1.0, float(np.abs(mu).max()))
    return mu, np.where(keep, sd, 1.0), keep


def standardize_apply(X: np.ndarray, mu, sd, keep) -> np.ndarray:
    return ((X.astype(np.float64) - mu) / sd)[:, keep]


def eta2(X: np.ndarray, y: np.ndarray) -> float:
    mu = X.mean(0)
    tot = ((X - mu) ** 2).sum()
    btw = sum((y == c).sum() * ((X[y == c].mean(0) - mu) ** 2).sum() for c in np.unique(y))
    return float(btw / tot)


def eta2_gram(G: np.ndarray, y: np.ndarray, idx: np.ndarray | None = None) -> float:
    """η² from the Gram matrix G = X Xᵀ (rows idx, with repeats for bootstrap)."""
    if idx is None:
        idx = np.arange(len(y))
    Gi, yi = G[np.ix_(idx, idx)], y[idx]
    n = len(idx)
    tot = np.trace(Gi) - Gi.sum() / n
    btw = -Gi.sum() / n
    for c in np.unique(yi):
        m = yi == c
        btw += Gi[np.ix_(m, m)].sum() / m.sum()
    return float(btw / tot)


def stratified_boot(y: np.ndarray, n_boot: int, seed: int = SEED) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(y == c) for c in np.unique(y)]
    return [np.concatenate([rng.choice(g, len(g)) for g in groups]) for _ in range(n_boot)]


def nearest_centroid_cv(X: np.ndarray, y: np.ndarray, folds: int = 5, seed: int = SEED) -> float:
    """Stratified k-fold nearest-class-mean accuracy with cosine similarity."""
    rng = np.random.default_rng(seed)
    fold = np.empty(len(y), int)
    for c in np.unique(y):
        idx = rng.permutation(np.flatnonzero(y == c))
        fold[idx] = np.arange(len(idx)) % folds
    Xn = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
    correct = 0
    classes = np.unique(y)
    for f in range(folds):
        tr, te = fold != f, fold == f
        C = np.stack([X[tr & (y == c)].mean(0) for c in classes])
        C /= np.maximum(np.linalg.norm(C, axis=1, keepdims=True), 1e-12)
        correct += (classes[(Xn[te] @ C.T).argmax(1)] == y[te]).sum()
    return float(correct / len(y))


def cos_stats(X: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Mean cosine between different rows of the same domain, and between rows of different domains."""
    Xn = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
    C = Xn @ Xn.T
    same = y[:, None] == y[None, :]
    off = ~np.eye(len(y), dtype=bool)
    return float(C[same & off].mean()), float(C[~same].mean())


def center_by(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    Z = X.copy()
    for c in np.unique(y):
        Z[y == c] -= X[y == c].mean(0)
    return Z


def participation_ratio(X: np.ndarray, y: np.ndarray) -> float:
    """(Σλ)² / Σλ² of the within-domain-centered covariance (eigenvalues from the n×n Gram)."""
    Z = center_by(X, y)
    lam = np.clip(np.linalg.eigvalsh(Z @ Z.T), 0, None)
    return float(lam.sum() ** 2 / (lam ** 2).sum())


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return float(c - h), float(c + h)


def retrieval(A: np.ndarray, B: np.ndarray, y: np.ndarray) -> dict:
    """Row i's A window should find row i's B window among the B windows of its domain (and B -> A).

    Each side is centered by its domain mean; cosine. Returns top-1, MRR, chance (mean 1/n_d), n and a Wilson CI.
    """
    hits, rr, chance, n = 0, 0.0, 0.0, 0
    for c in np.unique(y):
        m = y == c
        if m.sum() < 2:
            continue
        a = A[m] - A[m].mean(0)
        b = B[m] - B[m].mean(0)
        a /= np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)
        b /= np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-12)
        S = a @ b.T
        for M in (S, S.T):
            true = np.diag(M)
            rank = (M > true[:, None]).sum(1) + 1
            hits += int((rank == 1).sum())
            rr += float((1.0 / rank).sum())
            chance += 1.0  # chance top-1 = 1/n_d, summed over the n_d queries of this direction
            n += int(m.sum())
    lo, hi = wilson(hits, n)
    return {"top1": hits / n if n else float("nan"), "mrr": rr / n if n else float("nan"),
            "chance": chance / n if n else float("nan"), "n": n // 2, "top1_ci": [lo, hi]}


def same_row_cos(X1: np.ndarray, X2: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Mean cosine of the same row's two windows vs different rows of the same domain, after domain centering."""
    a = center_by(X1, y)
    b = center_by(X2, y)
    a /= np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)
    b /= np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-12)
    C = a @ b.T
    same = y[:, None] == y[None, :]
    off = ~np.eye(len(y), dtype=bool)
    return float(np.diag(C).mean()), float(C[same & off].mean())


def hsic_u(K: np.ndarray, L: np.ndarray) -> float:
    """Unbiased HSIC estimator (Song et al. 2012) on Gram matrices."""
    n = K.shape[0]
    K = K.copy()
    L = L.copy()
    np.fill_diagonal(K, 0)
    np.fill_diagonal(L, 0)
    one = np.ones(n)
    t1 = np.sum(K * L)
    t2 = (one @ K @ one) * (one @ L @ one) / ((n - 1) * (n - 2))
    t3 = 2.0 / (n - 2) * (one @ K) @ (L @ one)
    return float((t1 + t2 - t3) / (n * (n - 3)))


def cka_gram(K: np.ndarray, L: np.ndarray) -> float:
    """Debiased linear CKA from Gram matrices (K = X Xᵀ, L = Y Yᵀ)."""
    kl, kk, ll = hsic_u(K, L), hsic_u(K, K), hsic_u(L, L)
    return float(kl / np.sqrt(max(kk, 1e-30) * max(ll, 1e-30)))


def cka(X: np.ndarray, Y: np.ndarray) -> float:
    return cka_gram(X @ X.T, Y @ Y.T)


def retrieval_hits(A: np.ndarray, B: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Per-row top-1 hit rate, both directions averaged (0, 0.5 or 1); same centering as `retrieval`."""
    out = np.full(len(y), np.nan)
    for c in np.unique(y):
        m = np.flatnonzero(y == c)
        if len(m) < 2:
            continue
        a = A[m] - A[m].mean(0)
        b = B[m] - B[m].mean(0)
        a /= np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)
        b /= np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-12)
        S = a @ b.T
        h1 = (S > np.diag(S)[:, None]).sum(1) == 0
        h2 = (S.T > np.diag(S)[:, None]).sum(1) == 0
        out[m] = (h1.astype(float) + h2.astype(float)) / 2
    return out

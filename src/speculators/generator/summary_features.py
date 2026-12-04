"""Precomputed per-prompt generator inputs (LHTRAIN Track B, 2026-12-04).

A features file replaces the generator's default condition (the last prompt token's
target states, layers 2..34) with any fixed-width vector per prompt, e.g. the mean
of the target states over all prompt tokens or an UltraBERT embedding of the prompt
text. Rows are found by their prompt token ids, so training, validation, test and
OOD rows all read the same vector for the same prompt, and a row without a vector
is an error (never a silent fallback to the default condition).

File (safetensors):
    keys    uint8   [N, 32]  sha256 of the prompt token ids (see `prompt_key`)
    values  float32 [N, D]
    metadata: {"name": ..., "description": ...}
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file

MATRIX_NDIM = 2


def prompt_key(tokens) -> bytes:
    """sha256 over the prompt token ids as little-endian int64."""
    return hashlib.sha256(np.asarray(list(tokens), dtype="<i8").tobytes()).digest()


def file_sha256(path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def write_features(path, keys, values, *, name, description=""):
    """keys: list of 32-byte digests (unique); values: [N, D] float32."""
    if len(set(keys)) != len(keys):
        raise ValueError("Duplicate prompt keys in a features file")
    values = torch.as_tensor(values, dtype=torch.float32).contiguous()
    if values.ndim != MATRIX_NDIM or values.shape[0] != len(keys):
        raise ValueError("Features must be [N, D] with one row per key")
    if not torch.isfinite(values).all():
        raise ValueError("Non-finite features")
    key_tensor = torch.from_numpy(
        np.frombuffer(b"".join(keys), dtype=np.uint8).reshape(len(keys), 32).copy()
    )
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(".pending")
    save_file(
        {"keys": key_tensor, "values": values},
        str(pending),
        metadata={"name": name, "description": description},
    )
    pending.replace(path)


class SummaryFeatures:
    def __init__(self, settings):
        self.path = Path(settings.path).resolve()
        with safe_open(str(self.path), "pt") as handle:
            meta = handle.metadata() or {}
            keys = handle.get_tensor("keys")
            self.values = handle.get_tensor("values")
        if meta.get("name") != settings.name:
            raise ValueError(
                f"Features file {self.path} is {meta.get('name')!r}, "
                f"recipe asks for {settings.name!r}"
            )
        if self.values.dtype != torch.float32 or self.values.ndim != MATRIX_NDIM:
            raise ValueError("Features must be float32 [N, D]")
        raw = keys.numpy().tobytes()
        self.index = {raw[i * 32 : (i + 1) * 32]: i for i in range(keys.shape[0])}
        if len(self.index) != keys.shape[0]:
            raise ValueError("Duplicate prompt keys in a features file")
        self.width = int(self.values.shape[1])
        self.identity = {
            "name": settings.name,
            "sha256": file_sha256(self.path),
            "width": self.width,
            "rows": int(keys.shape[0]),
        }

    def get(self, tokens):
        location = self.index.get(prompt_key(tokens))
        if location is None:
            raise KeyError(
                f"No {self.identity['name']} features for a prompt of "
                f"{len(list(tokens))} tokens in {self.path}"
            )
        return self.values[location].clone()

    def record(self, directory):
        """Write the identity next to a run so evaluation can check it."""
        path = Path(directory) / "summary_features.json"
        path.write_text(json.dumps(self.identity, indent=1, sort_keys=True) + "\n")
        return path


def check_recorded(directory, features):
    """A run trained with features must be evaluated with the same features, and a
    run trained without them must not be evaluated with them."""
    path = Path(directory) / "summary_features.json"
    recorded = json.loads(path.read_text()) if path.is_file() else None
    current = None if features is None else features.identity
    if recorded != current:
        raise ValueError(
            f"Run {directory} was trained with summary features {recorded}, "
            f"this evaluation uses {current}"
        )


def runtime_features(runtime):
    """The features of a runtime's corpus, or None (default condition)."""
    return getattr(getattr(runtime.corpus, "cache", None), "features", None)


def summary_condition(online):
    """The identity of the generator's input for caches and records: "last"
    (default), the window-mean pool, or a features file's identity."""
    if online.summary_features is not None:
        return SummaryFeatures(online.summary_features).identity
    if online.summary_pool == "last":
        return "last"
    return {"pool": online.summary_pool, "window": online.summary_window}


def pool_states(states, boundary, online):
    """Generator input from extracted states [T, layers, width] (last layer is the
    supervision layer and is excluded) for a row whose boundary is `boundary`."""
    if online.summary_pool == "last":
        return states[boundary - 1, :-1].flatten().float().clone()
    start = max(0, boundary - online.summary_window)
    return states[start:boundary, :-1].float().mean(0).flatten().clone()


POOL_RECORD = "summary_pool.json"


def record_pool(directory, online):
    """Record a non-default pool next to a run (the default writes nothing, so
    earlier runs are unchanged)."""
    if online is not None and online.summary_pool != "last":
        condition = {"pool": online.summary_pool, "window": online.summary_window}
        (Path(directory) / POOL_RECORD).write_text(json.dumps(condition) + "\n")


def check_pool(directory, online):
    """Evaluate with the pool the run was trained with."""
    path = Path(directory) / POOL_RECORD
    recorded = json.loads(path.read_text()) if path.is_file() else "last"
    current = (
        "last"
        if online is None or online.summary_pool == "last"
        else {"pool": online.summary_pool, "window": online.summary_window}
    )
    if recorded != current:
        raise ValueError(
            f"Run {directory} was trained with summary pool {recorded}, "
            f"this evaluation uses {current}"
        )


def runtime_online(runtime):
    """The online settings of a runtime's corpus, or None (local, default pool)."""
    return getattr(getattr(runtime.corpus, "cache", None), "settings", None)

"""LHTRAIN Track A refresh evaluation (2026-12-04): teacher-forced τ by answer position when the drafter's LoRA is
re-generated every P answer tokens.

Built on `longhorizon/drift.py`: one HF target forward per row (bf16, SDPA, hooks on the outputs of decoder layers
1/9/17/25/33/35 = store layer ids 2/10/18/26/34/36), then the DFlash drafter's `_backbone_forward` at anchors on a fixed
grid (every 16th answer position, deterministic). Per block: accepted length = leading run of draft slots 1..15 equal
to the target's argmax, + 1.

Drafters (`--run`):
    base                 the released z-lab drafter, no adapters (= drift.py)
    <run dir>            a campaign run (`run_record_train.json` + `pretraining/<label>/checkpoint.pt`):
                         static LoRA (`fresh_lora`) or generator (`direct`; AMB or big generator)

Refresh (generator runs; P from `--periods`, e.g. 0,256,512,1024,2048):
    refresh points c ∈ {0, P, 2P, ...} in answer coordinates; boundary b = prompt_length + c.
    condition at b:  last        states[b - 1, layers 2..34]                        (20,480 fp32)
                     window_mean fp32 mean of states[max(0, b - 1024) : b, layers 2..34] (20,480 fp32)
    length input:    b (the boundary position; = prompt length at c = 0, as in training)
    P = 0:           no refresh, the c = 0 adapter for the whole answer.
    Base and static runs have no generator: every P gives the same numbers (P = 0 is enough).

Modes (`--mode`):
    recompute (primary)  segment j = answer positions [jP, (j+1)P): the drafter runs over the context with segment j's
                         adapter everywhere (context K/V included), and only anchors whose block starts in segment j
                         are scored.
    stale (secondary)    as recompute, but the context K/V of position t come from the adapter of the segment that
                         holds t (prompt positions: the c = 0 adapter), as a server that keeps its K/V cache across a
                         refresh would have them. The noise block (queries, its own K/V, o/MLP) uses segment j's
                         adapter. DFlash context K/V are k_proj/v_proj of the per-position fc features, so this is
                         exact: K/V of position t depend only on t's features and the adapter applied to them.

Source controls (`--source`, generator runs; 2026-12-05, after A4's refresh gain barely depended on P):
    own (default)        the row's own condition at every refresh point (above).
    once                 refresh a single time, at c = P: [0, P) uses the c = 0 adapter, [P, end) the adapter
                         generated at c = P. Same as own when the answer is shorter than 2P.
    xrow                 every adapter comes from another row (the previous row in the shard's order, i.e. the same
                         category, wrapping around): its condition and boundary at the same c, or at its last refresh
                         point if its answer is shorter. Tests whether the generator reads row-specific content.
    pos                  refresh only the generator's length input: condition from c = 0 (the prompt end) at every
                         refresh, boundary input prompt_length + c.
    cond                 refresh only the condition: the row's condition at c, boundary input fixed at prompt_length.
    Output directory: P<P>_<mode>-<source> (own: P<P>_<mode>, as before).

    refresh_eval.py run --run DIR|base --split validation|test|ood --periods 0,1024 [--mode recompute]
                        [--condition last|window_mean] [--source own|once|xrow] [--shard I --nshards N]
                        [--limit N] --out DIR
    refresh_eval.py merge --out DIR                 per (split, P, mode): pooled curves + per-row table
    refresh_eval.py selftest --run DIR [--rows 3]   consistency checks (see `selftest`)

Output per shard: `<out>/<split>/P<P>_<mode>/shard<I>.json`:
    meta  run, label, arm, condition, P, mode, split, git SHA, rows
    bins  {"all": {bin: [tau_sum, blocks]}, "reasoning": {...}} (1,024-token answer-position bins; sums so shards
          and runs merge exactly; "reasoning" = blocks that end before `</think>`)
    rows  per row: id, category, prompt_length, resp_len, think_end, tau_sum, blocks, and per-row bins (paired
          bootstrap and fixed-row curves)
"""

import argparse
import json
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F  # noqa: N812


ROOT = Path(__file__).resolve().parents[3]
TARGET = ROOT / "models/qwen3-8b"
BASE_DRAFTER = ROOT / "output/dflash-drafters/z-lab-qwen3-8b-dflash-b16/9b41424b7109f9c5413454f481b09a82b85333f4"
RELEASE = ROOT / "datasets/dyn-spec-qwen3-8b-thinking-v1/releases/t0001-nemotron-100k"
# The drift page's NEWMIX rows (2026-12-05, TTSCMP): thinking answers to NEWMIX test/validation + OOD v4 prompts,
# generated for the long-horizon study (other samples than the release's OOD v4 answers).
DRIFT_GEN = ROOT / "output/dflash-lora/longhorizon/evals_think"
DRIFT_SPLITS = {"lhnewmix": ("newmix-test", "newmix-validation"), "lhood": ("ood-v4",)}
LAYERS = [2, 10, 18, 26, 34, 36]
BLOCK = 16
CHUNK = 512  # anchors per drafter call
MIN_ANCHORS = 8  # FlexAttention needs Q_LEN = anchors * 16 >= 128
BIN = 1024
WINDOW = 1024
THINK_END = 151668
CONDITIONS = ("last", "window_mean")


def git_sha():
    return subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True,
                          check=True).stdout.strip()


# ----------------------------------------------------------------------------------------------------------- rows
def load_rows(split):
    """[(id, category, input_ids, prompt_length)] of the thinking validation / test / OOD v4 rows."""
    out = []
    if split in ("validation", "test"):
        ev = json.loads((RELEASE / "eval_splits.json").read_text())
        for subset, spec in sorted(ev["subsets"].items()):
            if spec["role"] != split:
                continue
            cat = subset.rsplit("-", 1)[0]
            t = pq.read_table(RELEASE / cat / subset / "validation.parquet",
                              columns=["primary_id", "input_ids", "prompt_length"]).to_pydict()
            by_id = {i: (ids, n) for i, ids, n in zip(t["primary_id"], t["input_ids"], t["prompt_length"], strict=True)}
            for r in spec["rows"]:
                ids, n = by_id[r["primary_id"]]  # KeyError: eval_splits and parquet disagree
                out.append((r["primary_id"], cat, ids, n))
    elif split == "ood":
        for f in sorted((RELEASE / "ood-v4").glob("ood-*-00000.parquet")):
            cat = f.name[: -len("-00000.parquet")]
            t = pq.read_table(f, columns=["primary_id", "input_ids", "prompt_length"]).to_pydict()
            out += [(i, cat, ids, n) for i, ids, n in zip(t["primary_id"], t["input_ids"], t["prompt_length"],
                                                          strict=True)]
    elif split in DRIFT_SPLITS:  # as drift.py: prompt + response tokens; category prefixed with the set
        import pandas as pd  # noqa: PLC0415

        prompts = pd.read_parquet(DRIFT_GEN / "prompts.parquet")
        resp = pd.concat([pd.read_parquet(f, columns=["id", "token_ids"])
                          for f in sorted(DRIFT_GEN.glob("responses_shard*.parquet"))])
        rows = prompts.merge(resp, on="id")
        rows = rows[rows.group.isin(DRIFT_SPLITS[split])]
        tag = "newmix" if split == "lhnewmix" else "ood"
        out += [(r.id, f"{tag}-{r.category}", [*map(int, r.prompt_token_ids), *map(int, r.token_ids)],
                 int(r.prompt_tokens)) for r in rows.itertuples(index=False)]
    else:
        raise ValueError(split)
    return sorted(out, key=lambda r: (r[1], r[0]))


# ------------------------------------------------------------------------------------------------- target states
def load_target(device):
    from transformers import AutoModelForCausalLM  # noqa: PLC0415

    return AutoModelForCausalLM.from_pretrained(TARGET, dtype=torch.bfloat16,
                                                attn_implementation="sdpa").to(device).eval()


def target_states(model, ids, device):
    """[T, 6, 4096] bf16: outputs of decoder layers (id - 1) for the store layer ids (= drift.py)."""
    got = {}
    hooks = [model.model.layers[i - 1].register_forward_hook(
        lambda mod, inp, out, i=i: got.__setitem__(i, (out[0] if isinstance(out, tuple) else out)[0]))
        for i in LAYERS]
    try:
        with torch.no_grad():
            model.model(input_ids=torch.tensor([ids], device=device), use_cache=False)
    finally:
        for h in hooks:
            h.remove()
    return torch.stack([got[i] for i in LAYERS], dim=1)


def condition_vector(states, boundary, condition):
    """The generator input at a boundary: [20,480] fp32 (layers 2..34, layer-major, as `states[b-1, :-1].flatten()`)."""
    if condition == "last":
        return states[boundary - 1, :-1].flatten().float()
    if condition == "window_mean":
        return states[max(0, boundary - WINDOW): boundary, :-1].float().mean(0).flatten()
    raise ValueError(condition)


# ------------------------------------------------------------------------------------------------------- drafters
class _Inputs:
    """Stand-in corpus for `engine.Runtime.attach_drafter` / `new_generator` (no data, only the summary width)."""

    def __init__(self, width):
        self.summaries = {"last": torch.empty(0, width)}

    def prepare(self, model):
        pass


class Drafter:
    """A drafter with its adapters (if any) set per segment. kind: base | static | generator."""

    def __init__(self, run, device, condition=None):
        self.device = torch.device(device)
        self.run = run
        if run == "base":
            from drift import load_drafter  # noqa: PLC0415

            self.kind, self.label, self.arm, self.condition = "base", "base", None, None
            self.drafter, self.paths, self.generator = load_drafter(device), {}, None
            return
        self._load_run(Path(run), condition)

    def _load_run(self, run, condition):  # noqa: C901
        from speculators.bank.config import BankConfig  # noqa: PLC0415
        from speculators.convert.entrypoints import maybe_convert_external_checkpoint  # noqa: PLC0415
        from speculators.generator.config import ExperimentConfig  # noqa: PLC0415
        from speculators.generator.engine import Runtime  # noqa: PLC0415
        from speculators.model import SpeculatorModel  # noqa: PLC0415

        record = json.loads((run / "run_record_train.json").read_text())
        job = record["job"]
        self.label, self.arm = job["label"], job["arm"]
        out = run / "pretraining" / self.label
        if job.get("full_finetune"):
            raise NotImplementedError("full fine-tune runs are not supported here")
        if (out / "summary_features.json").is_file():
            raise NotImplementedError("runs trained on precomputed summary features (Track B) are not supported here")
        cfg = ExperimentConfig.model_validate(json.loads((out / "configuration.json").read_text()))
        cfg = cfg.model_copy(update={"device": str(self.device)})
        bank = BankConfig.model_validate(json.loads(Path(cfg.bank_config).read_text()))
        recorded = recorded_condition(run)
        if condition is not None and recorded is not None and condition != recorded:
            raise ValueError(f"{run} was trained with condition {recorded!r}, --condition asks {condition!r}")
        self.condition = condition or recorded or "last"
        rt = Runtime.__new__(Runtime)
        rt.cfg, rt.bank, rt.device = cfg, bank, self.device
        rt.dtype = getattr(torch, cfg.dtype)
        rt.corpus = _Inputs(5 * 4096)
        drafter_path = job.get("drafter_model_path") or record["drafter"]["path"]
        source = maybe_convert_external_checkpoint(str(drafter_path), verifier=str(TARGET))
        config = SpeculatorModel.config_class.from_pretrained(source)
        config.speculators_config.verifier.name_or_path = str(TARGET)
        config.transformer_layer_config._attn_implementation = bank.execution.draft_attn_impl  # noqa: SLF001
        rt.attach_drafter(SpeculatorModel.from_pretrained(source, config=config, dtype=rt.dtype), adapters=True)
        self.rt, self.drafter, self.paths = rt, rt.drafter, rt.paths
        # install_adapters adds modules after attach's eval(): without this the adapters' dropout stays on.
        self.drafter.eval()
        if any(m.training for m in self.drafter.modules()):
            raise RuntimeError("drafter modules left in training mode")
        state = torch.load(out / "checkpoint.pt", map_location="cpu", weights_only=False)["model"]
        self.generator = None
        if self.arm == "fresh_lora":
            self.kind = "static"
            dtype = getattr(torch, job.get("adapter_dtype", "float32"))
            self.static = {name: (state[f"{path}.a"].to(self.device, dtype), state[f"{path}.b"].to(self.device, dtype))
                           for name, path in self.paths.items()}
            if set(state) != {f"{p}.{x}" for p in self.paths.values() for x in "ab"}:
                raise ValueError(f"{out}/checkpoint.pt does not hold this run's adapter factors")
            self.set_factors(self.static)
        else:
            self.kind = "generator"
            self.generator = rt.new_generator("last")
            self.generator.load_state_dict(state, strict=True)
            self.generator.eval()

    def factors(self, states, boundary):
        """Adapter factors for a refresh at `boundary` (generator), or the fixed ones."""
        if self.kind == "base":
            return None
        if self.kind == "static":
            return self.static
        summary = condition_vector(states, boundary, self.condition).to(self.device)[None]
        with torch.no_grad():
            return self.generator(summary, torch.tensor([boundary], device=self.device))

    def factors_from(self, summary, boundary):
        """Adapter factors from a given condition vector and boundary (xrow control)."""
        with torch.no_grad():
            return self.generator(summary.to(self.device)[None], torch.tensor([boundary], device=self.device))

    def set_factors(self, factors):
        if factors is None:
            return
        for name, path in self.paths.items():
            module = self.drafter.get_submodule(path)
            module.a.data, module.b.data = factors[name]


def recorded_condition(run):
    """`online.summary_pool` if the run recorded one (Track A); None for older runs (last token)."""
    for name in ("run_record_train.json",):
        found = _find_key(json.loads((run / name).read_text()), "summary_pool")
        if found is not None:
            return found
    for path in sorted((run / "pretraining").glob("*/*.json")):
        try:
            found = _find_key(json.loads(path.read_text()), "summary_pool")
        except (json.JSONDecodeError, UnicodeDecodeError):
            continue
        if found is not None:
            return found
    return None


def _find_key(value, key):
    if isinstance(value, dict):
        if key in value and isinstance(value[key], str):
            return value[key]
        for v in value.values():
            found = _find_key(v, key)
            if found is not None:
                return found
    elif isinstance(value, list):
        for v in value:
            found = _find_key(v, key)
            if found is not None:
                return found
    return None


# ----------------------------------------------------------------------------------------------- stale context K/V
@contextmanager
def stale_context(drafter, ranges):
    """Context K/V of positions [s, e) use `factors` for each (s, e, factors) in `ranges` (others: base only).

    Wraps `_project_kv` per attention instance; the block path (noise tokens) is untouched (= the adapter set on the
    module). `ranges=None`: no change.
    """
    if ranges is None:
        yield
        return
    from speculators.generator.model import AdapterLinear  # noqa: PLC0415

    keys = {id(drafter.drafter.get_submodule(path)): name for name, path in drafter.paths.items()}
    patched = []
    for layer in drafter.drafter.layers:
        attn = layer.self_attn
        if getattr(attn, "kv_lora_path", "both") not in ("both", "context"):
            continue
        orig = attn._project_kv  # noqa: SLF001

        def wrapped(target_hidden, hidden_states, attn=attn, orig=orig):
            k_ctx, k_noise, v_ctx, v_noise = orig(target_hidden, hidden_states)
            out = []
            for proj, ctx in (("k_proj", k_ctx), ("v_proj", v_ctx)):
                module = getattr(attn, proj)
                if not isinstance(module, AdapterLinear):
                    out.append(ctx)
                    continue
                key = keys[id(module)]
                ctx = module.base(target_hidden)
                pieces, start = [], 0
                for s, e, factors in ranges:
                    if s >= ctx.shape[1]:
                        break
                    e = min(e, ctx.shape[1])
                    if s != start:
                        raise ValueError("stale ranges must tile the context from 0")
                    a, b = factors[key]
                    pieces.append(ctx[:, s:e] + module.scale * F.linear(F.linear(target_hidden[:, s:e], a), b))
                    start = e
                if start < ctx.shape[1]:
                    raise ValueError("stale ranges do not cover the context")
                out.append(torch.cat(pieces, dim=1))
            return out[0], k_noise, out[1], v_noise

        attn._project_kv = wrapped  # noqa: SLF001
        patched.append(attn)
    try:
        yield
    finally:
        for attn in patched:
            del attn._project_kv  # noqa: SLF001


# ------------------------------------------------------------------------------------------------------ scoring
def score_anchors(drafter, states, ids, anchors, length, device):
    """Accepted length per anchor (absolute positions), drafter over the context [0, length)."""
    import speculators.models.dflash.core as dcore  # noqa: PLC0415 (lazy: merge needs no model code)

    hs = states[:length, :5].reshape(1, length, -1).to(device)
    last = states[:length, 5].unsqueeze(0).to(device)
    input_ids = torch.tensor([ids[:length]], device=device)
    loss_mask = torch.ones(1, length, dtype=torch.long, device=device)
    doc = torch.zeros(1, length, dtype=torch.long, device=device)
    taus = []
    orig = dcore.select_anchors
    try:
        for s in range(0, len(anchors), CHUNK):
            chunk = anchors[s:s + CHUNK]
            n = len(chunk)
            padded = np.concatenate([chunk, np.repeat(chunk[-1:], max(0, MIN_ANCHORS - n))])
            a = torch.tensor(padded, device=device)
            dcore.select_anchors = lambda lm, k, bs, a=a: (a, torch.ones_like(a, dtype=torch.bool))
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                _, logits, targets, mask, _ = drafter._backbone_forward(  # noqa: SLF001
                    hs, input_ids, loss_mask, last, doc, max_anchors=len(a))
            correct = (logits.argmax(-1) == targets.argmax(-1)).reshape(-1, BLOCK)[:, 1:]
            valid = mask.bool().reshape(-1, BLOCK)[:, 1:]
            run = torch.logical_and(correct, valid).float().cumprod(-1).sum(-1) + 1
            taus.append(run[:n].cpu().numpy())
    finally:
        dcore.select_anchors = orig
    return np.concatenate(taus) if taus else np.array([])


def donor_conditions(model, states, prompt_len, step):
    """{c: (condition vector on CPU, boundary)} at every multiple of `step` in the answer (xrow donor)."""
    answer = states.shape[0] - prompt_len
    return {c: (condition_vector(states, prompt_len + c, model.condition).cpu(), prompt_len + c)
            for c in range(0, answer, step or answer)}


def row_taus(model, states, ids, prompt_len, period, mode, device, source="own", donor=None):
    """(answer positions of the anchors, τ) for one row at refresh period `period`."""
    T = len(ids)
    anchors = np.arange(prompt_len, T - BLOCK + 1, BLOCK)
    if len(anchors) == 0:
        return anchors, np.array([])
    answer = T - prompt_len
    if period == 0 or model.kind != "generator":
        cuts = [0]
    elif source == "once":
        cuts = [0, period] if answer > period else [0]
    else:
        cuts = list(range(0, answer, period))
    seg_end = [*cuts[1:], answer]
    if source == "xrow" and model.kind == "generator":
        usable = [c for c in donor if period == 0 and c == 0 or period and c % period == 0]
        factors = [model.factors_from(*donor[max(x for x in usable if x <= c)]) for c in cuts]
    elif source == "pos" and model.kind == "generator":
        first = condition_vector(states, prompt_len, model.condition)
        factors = [model.factors_from(first, prompt_len + c) for c in cuts]
    elif source == "cond" and model.kind == "generator":
        factors = [model.factors_from(condition_vector(states, prompt_len + c, model.condition), prompt_len)
                   for c in cuts]
    else:
        factors = [model.factors(states, prompt_len + c) for c in cuts]
    taus = np.zeros(len(anchors))
    rel = anchors - prompt_len
    for j, (c, e) in enumerate(zip(cuts, seg_end, strict=True)):
        sel = np.flatnonzero((rel >= c) & (rel < e))
        if len(sel) == 0:
            continue
        model.set_factors(factors[j])
        length = min(T, int(anchors[sel[-1]]) + 2 * BLOCK)
        ranges = None
        if mode == "stale" and model.kind == "generator":
            bounds = [0] + [prompt_len + x for x in cuts[1: j + 1]] + [length]
            ranges = [(bounds[i], bounds[i + 1], factors[i]) for i in range(j + 1)]
        with stale_context(model, ranges):
            taus[sel] = score_anchors(model.drafter, states, ids, anchors[sel], length, device)
    return rel, taus


# --------------------------------------------------------------------------------------------------------- run
def _bins(pos, taus, keep):
    out = {}
    for b in np.unique(pos[keep] // BIN):
        m = keep & (pos // BIN == b)
        out[str(int(b) * BIN)] = [float(taus[m].sum()), int(m.sum())]
    return out


def _merge_bins(into, add):
    for k, (s, n) in add.items():
        cur = into.setdefault(k, [0.0, 0])
        cur[0] += s
        cur[1] += n


def run(args):
    device = "cuda"
    periods = [int(p) for p in args.periods.split(",")]
    out = Path(args.out)
    tag = args.mode if args.source == "own" else f"{args.mode}-{args.source}"
    dst = {p: out / args.split / f"P{p}_{tag}" / f"shard{args.shard}.json" for p in periods}
    if all(d.exists() for d in dst.values()):
        print("done already")
        return
    rows = load_rows(args.split)[args.shard::args.nshards]
    if args.limit:
        rows = rows[: args.limit]
    model = Drafter(args.run, device, args.condition)
    if args.source != "own" and model.kind != "generator":
        raise ValueError("--source once|xrow needs a generator run")
    if model.kind != "generator" and periods != [0]:
        print(f"{model.kind} drafter: no generator, every P equals P=0; evaluating P=0 only")
        periods = [0]
        dst = {0: dst.get(0, out / args.split / f"P0_{tag}" / f"shard{args.shard}.json")}
    target = load_target(device)
    sha = git_sha()
    partial = out / args.split / f".partial_{tag}_shard{args.shard}_P{'-'.join(map(str, periods))}.json"
    recs = {p: [] for p in periods}
    if partial.exists():
        recs = {int(k): v for k, v in json.loads(partial.read_text()).items()}
    done = {r["id"] for r in recs[periods[0]]}
    t0, new = time.time(), 0
    step = int(np.gcd.reduce([p for p in periods if p])) if any(periods) else 0
    donor = None
    for k, (rid, cat, ids, plen) in enumerate(rows, 1):
        if rid in done:
            continue
        ids = [int(x) for x in ids]
        if args.source == "xrow" and donor is None:  # the previous row in order (wrapping): exact on resume too
            _, _, d_ids, d_plen = rows[k - 2]
            d_states = target_states(target, [int(x) for x in d_ids], device)
            donor = donor_conditions(model, d_states, d_plen, step)
            del d_states
        states = target_states(target, ids, device)
        resp = ids[plen:]
        think_end = resp.index(THINK_END) + 1 if THINK_END in resp else len(resp)
        for p in periods:
            pos, taus = row_taus(model, states, ids, plen, p, args.mode, device, args.source, donor)
            allm = np.ones(len(pos), bool)
            reason = pos + BLOCK <= think_end
            recs[p].append({"id": rid, "category": cat, "prompt_length": plen, "resp_len": len(resp),
                            "think_end": think_end, "tau_sum": float(taus.sum()), "blocks": len(taus),
                            "bins": {"all": _bins(pos, taus, allm), "reasoning": _bins(pos, taus, reason)}})
        if args.source == "xrow":
            donor = donor_conditions(model, states, plen, step)
        del states
        new += 1
        if new % 10 == 0:
            partial.parent.mkdir(parents=True, exist_ok=True)
            partial.write_text(json.dumps(recs))
            print(f"shard {args.shard}: {k}/{len(rows)} rows, {time.time() - t0:.0f}s", flush=True)
    for p in periods:
        bins = {"all": {}, "reasoning": {}}
        for r in recs[p]:
            for key in bins:
                _merge_bins(bins[key], r["bins"][key])
        meta = {"run": args.run, "label": model.label, "kind": model.kind, "arm": model.arm,
                "condition": model.condition, "P": p, "mode": args.mode, "source": args.source,
                "split": args.split, "shard": args.shard,
                "nshards": args.nshards, "limit": args.limit, "rows": len(recs[p]), "git_sha": sha, "bin": BIN,
                "window": WINDOW if model.condition == "window_mean" else None, "anchor_grid": BLOCK}
        dst[p].parent.mkdir(parents=True, exist_ok=True)
        dst[p].write_text(json.dumps({"meta": meta, "bins": bins, "rows": recs[p]}))
        tau = sum(r["tau_sum"] for r in recs[p]) / max(1, sum(r["blocks"] for r in recs[p]))
        print(f"P={p} {args.mode}: {len(recs[p])} rows, tau {tau:.4f} -> {dst[p]}")
    partial.unlink(missing_ok=True)
    print(f"shard {args.shard}: done {len(rows)} rows {time.time() - t0:.0f}s")


def merge(args):
    """Per (split, P, mode) directory: pooled τ curve by bin, overall τ, and the per-row table (rows.json)."""
    out = Path(args.out)
    summary = {}
    for d in sorted(p for p in out.glob("*/P*_*") if p.is_dir()):
        shards = [json.loads(f.read_text()) for f in sorted(d.glob("shard*.json"))]
        if not shards:
            continue
        rows = [r for s in shards for r in s["rows"]]
        bins = {"all": {}, "reasoning": {}}
        for r in rows:
            for key in bins:
                _merge_bins(bins[key], r["bins"][key])
        curves = {key: [{"bin": int(b), "tau": s / n, "blocks": n,
                         "rows": sum(1 for r in rows if b in r["bins"][key])}
                        for b, (s, n) in sorted(v.items(), key=lambda kv: int(kv[0]))] for key, v in bins.items()}
        name = f"{d.parent.name}/{d.name}"
        summary[name] = {"meta": {k: v for k, v in shards[0]["meta"].items() if k not in ("shard",)},
                         "shards": len(shards), "rows": len(rows),
                         "tau": sum(r["tau_sum"] for r in rows) / max(1, sum(r["blocks"] for r in rows)),
                         "row_mean_tau": float(np.mean([r["tau_sum"] / r["blocks"] for r in rows if r["blocks"]])),
                         "curves": curves}
        (d / "rows.json").write_text(json.dumps(rows))
        print(f"{name}: rows {len(rows)} tau {summary[name]['tau']:.4f}")
    (out / "summary.json").write_text(json.dumps(summary, indent=1))


# -------------------------------------------------------------------------------------------------------- checks
def selftest(args):
    """Consistency on a few test rows (prints a table; raises on a failed exact check):

    1. base: this harness (autocast) vs drift.py `block_taus` (no autocast) on the same states: share of identical
       blocks and mean τ of both;
    2. base: P = 0 and P = 1024 recompute (segmented, truncated context) agree up to bf16 noise: different anchor
       counts and context lengths per call change the FlexAttention tiling and flip ~0-1 % of argmaxes, both ways
       (measured 2026-12-04: 0 / 0.4 / 1.3 % of blocks on 3 rows, Δ mean τ ≤ 0.013 on a 78-block row);
    3. run: stale with one range = the active adapter equals recompute (the K/V patch is exact);
    4. run: P = 0, 1024 recompute and stale run, τ reported.
    """
    import drift  # noqa: PLC0415

    device = "cuda"
    rows = load_rows("test")[:: max(1, 600 // args.rows)][: args.rows]
    target = load_target(device)
    base = Drafter("base", device)
    run = Drafter(args.run, device) if args.run else None
    for rid, _, ids, plen in rows:
        ids = [int(x) for x in ids]
        states = target_states(target, ids, device)
        _, d_taus, _ = drift.block_taus(base.drafter, states, ids, plen, device)
        _, b0 = row_taus(base, states, ids, plen, 0, "recompute", device)
        print(f"row {rid[:10]} T={len(ids)} blocks={len(b0)}: drift tau {d_taus.mean():.4f}, harness tau "
              f"{b0.mean():.4f}, identical {(d_taus == b0).mean():.4f}")
        _, b1 = row_taus_segmented_base(base, states, ids, plen, 1024, device)
        same = (b0 == b1).mean()
        print(f"  base P=0 vs segmented P=1024: identical {same:.4f}, tau {b0.mean():.4f} vs {b1.mean():.4f}")
        if same < 0.97:  # bf16 kernel tiling flips a few argmaxes; more is a bug
            raise AssertionError("segmented base differs beyond bf16 noise")
        if run is None or run.kind != "generator":
            continue
        f0 = run.factors(states, plen)
        run.set_factors(f0)
        anchors = np.arange(plen, min(len(ids), plen + 4096) - BLOCK + 1, BLOCK)
        length = min(len(ids), int(anchors[-1]) + 2 * BLOCK)
        r_taus = score_anchors(run.drafter, states, ids, anchors, length, device)
        with stale_context(run, [(0, length, f0)]):
            s_taus = score_anchors(run.drafter, states, ids, anchors, length, device)
        print(f"  run stale(one range) vs recompute: identical {(r_taus == s_taus).mean():.4f}")
        for p in (0, 1024):
            for mode in ("recompute", "stale"):
                _, t = row_taus(run, states, ids, plen, p, mode, device)
                print(f"  run P={p} {mode}: tau {t.mean():.4f}")


def row_taus_segmented_base(model, states, ids, prompt_len, period, device):
    """row_taus' segmentation (per-segment truncated context) with no adapters: must equal P = 0."""
    T = len(ids)
    anchors = np.arange(prompt_len, T - BLOCK + 1, BLOCK)
    rel = anchors - prompt_len
    taus = np.zeros(len(anchors))
    for c in range(0, T - prompt_len, period):
        sel = np.flatnonzero((rel >= c) & (rel < c + period))
        if len(sel):
            length = min(T, int(anchors[sel[-1]]) + 2 * BLOCK)
            taus[sel] = score_anchors(model.drafter, states, ids, anchors[sel], length, device)
    return rel, taus


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["run", "merge", "selftest"])
    ap.add_argument("--run", default="base")
    ap.add_argument("--split", default="test", choices=["validation", "test", "ood", *DRIFT_SPLITS])
    ap.add_argument("--periods", default="0")
    ap.add_argument("--mode", default="recompute", choices=["recompute", "stale"])
    ap.add_argument("--condition", choices=CONDITIONS, default=None,
                    help="generator input; default: the run's recorded online.summary_pool, else last")
    ap.add_argument("--source", default="own", choices=["own", "once", "xrow", "pos", "cond"],
                    help="adapter source control (generator runs): own | once | xrow | pos | cond (see the docstring)")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--rows", type=int, default=3)
    ap.add_argument("--out")
    a = ap.parse_args()
    {"run": run, "merge": merge, "selftest": selftest}[a.cmd](a)


if __name__ == "__main__":
    import sys

    sys.path.insert(0, str(ROOT / "scripts/dflash_port/longhorizon"))
    main()

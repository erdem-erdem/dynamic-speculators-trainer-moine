"""Read-only: re-extract N pool rows via the running vLLM and compare bitwise with the NEWMIX 24K store."""
import json, random, sys, time
from pathlib import Path
ROOT = Path("/workspace/yusuf/dyn-spec/dynamic-speculators-trainer")
sys.path.insert(0, str(ROOT / "scripts/dflash_port"))
import run_arm, fill_activation_store as fas
from speculators.generator.activation_store import compare_with_fresh
from speculators.generator.local_campaign import load_local_inputs
from speculators.generator.online_activations import OnlineActivations

n = int(sys.argv[1])
res = run_arm.resolve(ROOT / "examples/dflash-lora/newmix/smoke_amb_r64_24k.yaml", tier="x",
    output_root=Path(sys.argv[2]), wandb=False, store_mode="read", hub=False, materialize=True)
cfg = res.cfg
cfg.online.shared_dir = Path("/tmp/speculators-dflash-online-amb-full")  # where the running extractor writes
job = run_arm.training_job(cfg)
inputs = load_local_inputs(cfg)
pool = fas.pool_indices(inputs, job)
val = set(i for s in job["validation_subsets"] for i in inputs.subsets[s]["validation_indices"])
rng = random.Random(0)
v = [i for i in pool if i in val]; t = [i for i in pool if i not in val]
idx = rng.sample(v, n // 2) + rng.sample(t, n - n // 2)
cache = OnlineActivations(cfg, inputs.rows, inputs.banks["math"])
t0 = time.time()
import torch
per=[]
try:
    for i in idx:
        r=cache.rows[i]; toks=r["input_ids"]
        st=cache.store.get(toks, summary=False); store=cache.store; cache.store=None
        try: fr=cache._generate(i, False)
        finally: cache.store=store
        h0,h1=st["hidden_states"].float(),fr["hidden_states"].float()
        rel=((h0-h1).abs().max()/h0.abs().max()).item()
        mrel=((h0-h1).abs().mean()/h0.abs().mean()).item()
        per.append(dict(i=i,len=len(toks),same=torch.equal(st["hidden_states"],fr["hidden_states"]),rel_max=rel,mean_rel=mrel))
    out=dict(rows=len(per),identical=sum(p["same"] for p in per),
      differing=[p for p in per if not p["same"]],
      worst_rel_max=max(p["rel_max"] for p in per), worst_mean_rel=max(p["mean_rel"] for p in per))
finally:
    cache.close()
out.update(validation_rows=n // 2, train_rows=n - n // 2, seconds=round(time.time() - t0, 1),
           tokens=sum(len(inputs.rows[i]["input_ids"]) for i in idx))
print(json.dumps(out, indent=1))

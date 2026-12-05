"""Test-Time Speculation (TTS) loss and update, vendored from the authors' repository.

Source: https://github.com/avinkumarUT/test-time-speculation, commit bee77c8b469b75762ee829aa07bb846ec9afc682
(Kumar, Sanghavi, Das, "Test-Time Speculation", arXiv 2605.09329). Licensed under the Apache License 2.0
(http://www.apache.org/licenses/LICENSE-2.0); copyright the original authors.

Taken from:
  python/sglang/srt/speculative/tts_loss.py      lk_per_position                         (verbatim)
  python/sglang/srt/speculative/dflash_tts.py    DFlashTTSConfig defaults                 (fields used here)
                                                 DFlashTTSState.compute_loss              (tp_size == 1 branch)
                                                 DFlashTTSState._position_weights          (verbatim)
                                                 DFlashTTSState._backward_and_step         (synchronous, tp_size == 1,
                                                                                            float32 optimizer dtype)
                                                 DFlashTTSState._move_grads_to_step_params (verbatim logic)
                                                 DFlashTTSState._write_back_masters        (verbatim logic)
                                                 DFlashTTSState.reset / _restore           (weights, masters, Adam)
Changes (ours, 2026-12-05):
  - The tensor-parallel branches are removed (one GPU), and so are the asynchronous side stream (it changes only when
    the step runs, not what it computes), the KL gate (off by default) and the failure bookkeeping of the server.
  - `TTSUpdater` holds the state that `DFlashTTSState` holds for one request: the bf16 parameters, their pretrained
    snapshot, float32 masters and a `torch.optim.Adam` over the masters.
  - The parity of this module with the original is tested in `tests/test_parity.py` (run in the authors' venv).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F  # noqa: N812


# --------------------------------------------------------------------------------------------- tts_loss.py (verbatim)
def lk_per_position(p_target: torch.Tensor, log_p_draft: torch.Tensor) -> torch.Tensor:
    """-log(sum_x min(p(x), q(x))) over the last dimension.

    sum_x min(p, q) equals 1 - TV(p, q) and is the probability that a token
    drafted from q is accepted against p, so this minimizes the quantity that
    acceptance depends on directly.
    """
    alpha = torch.min(p_target, log_p_draft.exp()).sum(dim=-1).clamp_min(1e-8)
    return -torch.log(alpha)


# ------------------------------------------------------------------------------------------------ DFlashTTSConfig
@dataclass
class TTSConfig:
    """The fields of `DFlashTTSConfig` used here, with its defaults. The bs = 1 protocol (`run_bs1.py`) sets
    lr 1e-5, loss "lk" and freq 1."""

    lr: float = 1e-5
    tts_loss: str = "lk"
    tts_lambda: float = 0.9
    freq: int = 1
    pos_weight_gamma: float = 7.0
    grad_clip: float = 1.0
    # Ours (TTSCMP 2026-12-05, deadline): torch.optim.Adam(fused=True) instead of the repo's default (foreach).
    # Same algorithm; not bit-equal (V4f checks it to a tolerance). Default False = the repo's optimizer.
    fused_adam: bool = False


# ------------------------------------------------------------------------------------- DFlashTTSState (loss part)
def position_weights(num_positions: int, gamma: float, device) -> torch.Tensor:
    """w_k = exp(-k / gamma) for the k-th drafted position, k = 0..B-2."""
    gamma = max(gamma, 1e-6)
    ks = torch.arange(num_positions, device=device, dtype=torch.float32)
    return torch.exp(-ks / gamma)


def compute_loss(cfg: TTSConfig, *, draft_hidden: torch.Tensor, target_logits: torch.Tensor,
                 lm_head_weight: torch.Tensor):
    """`DFlashTTSState.compute_loss` for tp_size == 1.

    draft_hidden:   [bs, B, hidden], with grad (the final-norm output of the block forward)
    target_logits:  [bs * B, vocab], the target's verify logits of the same block (row k predicts block position k + 1)
    lm_head_weight: [vocab, hidden], the target's head (a constant of the loss)

    Returns `(divergence_term, ce_term)`; `ce_term` is None for "lk". The loss is the first term for "lk" and
    `lambda * divergence_term + (1 - lambda) * ce_term` for "kl".
    """
    bs, block_size, hidden_size = draft_hidden.shape
    num_positions = block_size - 1
    if num_positions <= 0:
        raise ValueError("DFlash TTS: a block of size 1 has no drafted position.")

    head_input = draft_hidden[:, 1:block_size, :].to(lm_head_weight.dtype).reshape(-1, hidden_size)
    draft_logits = torch.matmul(head_input, lm_head_weight.detach().T)
    vocab = draft_logits.shape[-1]
    if target_logits.numel() != bs * block_size * vocab:
        raise RuntimeError(
            f"DFlash TTS: draft logits have vocabulary {vocab} but the target logits have shape "
            f"{tuple(target_logits.shape)} for bs={bs}, block_size={block_size}.")
    draft_logits = draft_logits.view(bs, num_positions, vocab)

    # The target verifies causally: row k predicts block position k + 1, so rows 0..B-2 pair with the draft's
    # positions 1..B-1.
    target_logits = target_logits.view(bs, block_size, vocab)[:, :num_positions, :].detach()

    draft_logits_f = draft_logits.float()
    log_p_draft = F.log_softmax(draft_logits_f, dim=-1)
    log_p_target = F.log_softmax(target_logits.float(), dim=-1)
    p_target = log_p_target.exp()
    pos_weights = position_weights(num_positions, cfg.pos_weight_gamma, draft_logits.device)
    weight_sum = pos_weights.sum().clamp_min(1e-6)

    if cfg.tts_loss == "lk":
        per_pos_lk = lk_per_position(p_target, log_p_draft)
        return (per_pos_lk * pos_weights).sum() / (bs * weight_sum), None

    per_pos_kl = (p_target * (log_p_target - log_p_draft)).masked_fill(p_target == 0, 0.0).sum(dim=-1)
    with torch.no_grad():
        self_targets = draft_logits.argmax(dim=-1)
    per_pos_ce = F.cross_entropy(draft_logits_f.reshape(-1, vocab), self_targets.reshape(-1),
                                 reduction="none").reshape(bs, num_positions)
    kl_term = (per_pos_kl * pos_weights).sum() / (bs * weight_sum)
    ce_term = (per_pos_ce * pos_weights).sum() / (bs * weight_sum)
    return kl_term, ce_term


def total_loss(cfg: TTSConfig, divergence_term, ce_term):
    """As in `DFlashTTSState.step`."""
    if ce_term is None:
        return divergence_term
    lam = cfg.tts_lambda
    return lam * divergence_term + (1.0 - lam) * ce_term


# ---------------------------------------------------------------------------------- DFlashTTSState (update part)
class TTSUpdater:
    """One request's full-weight TTS state: float32 masters, Adam over them, the pretrained snapshot.

    `params`: the drafter parameters the block forward uses (the repo excludes `fc` and `hidden_norm`, which the
    loss cannot reach, from stepping by never giving them a gradient; we pass only the reachable ones).
    """

    def __init__(self, cfg: TTSConfig, params):
        self.cfg = cfg
        self._params = list(params)
        self._snapshot = [p.detach().clone() for p in self._params]
        if all(p.dtype == torch.float32 for p in self._params):
            self._masters = None
            self._step_params = self._params
        else:
            self._masters = [p.detach().float().clone().requires_grad_(True) for p in self._params]
            self._step_params = self._masters
        self._optimizer = torch.optim.Adam(self._step_params, lr=cfg.lr, **({"fused": True} if cfg.fused_adam else {}))
        self.update_ct = 0
        self.nonfinite_ct = 0
        self.finite_all = None

    # DFlashTTSState.reset / _restore: weights, masters and optimizer state back to the pretrained values.
    def reset(self) -> None:
        with torch.no_grad():
            for param, snap in zip(self._params, self._snapshot):
                param.copy_(snap)
            if self._masters is not None:
                for master, snap in zip(self._masters, self._snapshot):
                    master.copy_(snap.float())
        self._optimizer.state.clear()
        self._free_grads()
        self.update_ct = 0
        self.finite_all = None

    def all_finite(self) -> bool:
        """Whether every update since the last reset was finite (one host sync)."""
        return True if self.finite_all is None else bool(self.finite_all)

    def _free_grads(self) -> None:
        for p in self._params:
            p.grad = None
        if self._masters is not None:
            for m in self._masters:
                m.grad = None

    def _move_grads_to_step_params(self) -> None:
        for param, step_param in zip(self._params, self._step_params):
            if param.grad is not None:
                step_param.grad = param.grad.to(torch.float32)
                param.grad = None

    def _write_back_masters(self) -> None:
        with torch.no_grad():
            for param, master in zip(self._params, self._masters):
                if master.grad is not None:
                    param.copy_(master)

    def backward_and_step(self, loss: torch.Tensor, eager_check: bool = True) -> bool:
        """`_backward_and_step`, synchronous, tp_size == 1. Returns whether the update was finite.

        As in the repo, a non-finite update restores the pretrained weights (there: at the next fence).
        `eager_check=False` (ours, for speed): no host sync; the finiteness is accumulated on the GPU in
        `self.finite_all` and read with `all_finite()`; the caller re-runs with the eager check if it is False."""
        self._free_grads()
        loss.backward()
        if self._step_params is not self._params:
            self._move_grads_to_step_params()
        clip = self.cfg.grad_clip > 0
        finite = torch.isfinite(loss.detach())
        total_norm = torch.nn.utils.clip_grad_norm_(self._step_params,
                                                    self.cfg.grad_clip if clip else float("inf"))
        finite = finite & torch.isfinite(total_norm)
        self._optimizer.step()
        if self._masters is not None:
            self._write_back_masters()
        self._free_grads()
        self.update_ct += 1
        if not eager_check:
            self.finite_all = finite if self.finite_all is None else (self.finite_all & finite)
            return True
        if not bool(finite):
            self.nonfinite_ct += 1
            self.reset()
            return False
        return True

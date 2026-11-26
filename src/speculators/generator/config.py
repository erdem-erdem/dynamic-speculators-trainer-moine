"""Controls for experiments, independent of completed bank configurations."""

from pathlib import Path
from typing import Literal

import yaml
from pydantic import Field, model_serializer, model_validator

from speculators.bank.config import Settings

Condition = Literal["last", "last_mean", "projected"]
CONDITIONS = ("last", "last_mean", "projected")
ADAPTER_MODULES = (
    "up_proj",
    "down_proj",
    "gate_proj",
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
)


class Architecture(Settings):
    encoder_hidden: int = Field(default=512, ge=1)
    example_dim: int = Field(default=128, ge=1)
    condition_dim: int = Field(default=64, ge=1)
    descriptor_dim: int = Field(default=32, ge=1)
    decoder_width: int = Field(default=512, ge=1)
    residual_blocks: int = Field(default=2, ge=1)
    # GENDIAG 2026-11-16: "constant" trains a context-free twin (the generator
    # sees an all-zero summary and length 1 for every row, so it can only learn
    # one LoRA through its own parameterization). Omitted from the dump at the
    # default so earlier run identities are unchanged.
    input_mode: Literal["prompt", "constant"] = "prompt"
    # GENDIAG 2026-11-16: centred heads. The head weights see only the row's
    # deviation of the decoder output from its mean (batch mean in training, a
    # running mean in evaluation), so the prompt-independent part of every
    # factor must live in the head biases. Omitted from the dump when False.
    head_centering: bool = False
    # AMB 2026-11-21: "core" generates only an r x r matrix per module,
    # dW = scale * B @ (I + g(x)) @ A, with A and B trained static parameters
    # shared by all prompts (float32 masters) and g(x) from a zero-initialised
    # head, so training starts as a plain static LoRA. "factors" (default)
    # generates A and B per prompt. Omitted from the dump at the default so
    # earlier run identities are unchanged.
    parameterization: Literal["factors", "core"] = "factors"
    # BACKBONES 2026-11-26 (dflash_port/backbones/PLAN.md): "legacy" is
    # LoRAGenerator; any other value builds TokenLoRAGenerator
    # (speculators.generator.backbones) with that backbone over 1 output token
    # per (layer, module type, rank index). The fields below configure it and
    # are all omitted from the dump when backbone == "legacy", so earlier run
    # identities are unchanged. depth None = the arm's default (PLAN §3).
    backbone: Literal[
        "legacy", "mlp", "attn_self", "attn_cross", "attn_crossonly",
        "denoise", "conv1d", "conv2d", "hyperconv",
    ] = "legacy"
    width: int = Field(default=1024, ge=1)
    depth: int | None = Field(default=None, ge=1)
    heads: int = Field(default=16, ge=1)
    denoise_steps: int = Field(default=4, ge=1)
    denoise_sigma: float = Field(default=1.0, ge=0)
    # Recompute each backbone block in the backward pass (memory for compute).
    # Changes no number; part of the dump only for new backbones.
    checkpointing: bool = False
    # Verifier layers concatenated in the summary (5 x 4096 for Qwen3-8B); the
    # summary is split into this many condition tokens.
    condition_layers: int = Field(default=5, ge=1)
    # Readout multiplier on the unembedding output (dA, dB = m * U(LN(h))). With Adam,
    # the per-step change of the generated factors scales with m; 1/sqrt(width) keeps it
    # of the order of a static LoRA's (PLAN §10 I-14).
    unembed_multiplier: float = Field(default=1.0, gt=0)

    @model_serializer(mode="wrap")
    def _omit_default_input_mode(self, handler):
        data = handler(self)
        if data.get("backbone") == "legacy":
            for key in BACKBONE_FIELDS:
                data.pop(key, None)
        if data.get("input_mode") == "prompt":
            data.pop("input_mode")
        if data.get("head_centering") is False:
            data.pop("head_centering")
        if data.get("parameterization") == "factors":
            data.pop("parameterization")
        return data

    @model_validator(mode="after")
    def core_without_centring(self):
        if self.parameterization == "core" and self.head_centering:
            raise ValueError("parameterization='core' does not support head_centering")
        return self

    @model_validator(mode="after")
    def backbone_requirements(self):
        if self.backbone != "legacy":
            if self.parameterization != "factors":
                raise ValueError("New backbones require parameterization='factors'")
            if self.head_centering:
                raise ValueError("New backbones do not support head_centering")
            if self.width % self.heads:
                raise ValueError("Backbone width must be divisible by heads")
        return self


BACKBONE_FIELDS = (
    "backbone", "width", "depth", "heads", "denoise_steps", "denoise_sigma", "checkpointing",
    "condition_layers", "unembed_multiplier",
)
CONTRASTIVE_DEFAULTS = {
    "contrastive_weight": 0.0,
    "contrastive_margin": 0.05,
    "contrastive_microbatches": 1,
}


class Optimization(Settings):
    loss_fn: str | None = None  # None inherits the bank's drafter loss.
    lr: float = Field(default=1e-4, gt=0)
    weight_decay: float = Field(default=0.01, ge=0)
    max_grad_norm: float = Field(default=0.85, gt=0)
    warmup_updates: int = Field(default=0, ge=0)
    conditioning_epochs: int = Field(default=5, ge=1)
    pretraining_updates: int = Field(default=1000, ge=1)
    pretraining_validation_interval: int = Field(default=250, ge=1)
    episodes_per_update: int = Field(default=4, ge=1)
    adaptation_epochs: Literal[1] = 1
    checkpoint_interval: int = Field(default=100, ge=1)
    log_interval: int = Field(default=10, ge=1)
    token_budget: int = Field(default=8192, ge=2)
    # BACKBONES 2026-11-26 (PLAN §4): cross-apply contrastive hinge. Each
    # episode's rows are also scored with a partner episode's LoRA (partner
    # drawn uniformly from the other episodes of the update, seeded);
    # L_contr = mean relu(margin * L_own.detach() - (L_cross - L_own)), added
    # with this weight. Omitted from the dump at the defaults, so earlier run
    # identities are unchanged.
    contrastive_weight: float = Field(default=0.0, ge=0)
    contrastive_margin: float = Field(default=0.05, ge=0)
    contrastive_microbatches: int = Field(default=1, ge=1)

    @model_serializer(mode="wrap")
    def _omit_default_contrastive(self, handler):
        data = handler(self)
        for key, default in CONTRASTIVE_DEFAULTS.items():
            if key in data and data[key] == default:
                data.pop(key)
        return data


class Context(Settings):
    min_examples: int = Field(default=1, ge=1)
    max_examples: int = Field(default=8, ge=1, le=8)
    evaluation_sizes: list[int] = Field(default_factory=lambda: [1, 4, 8])

    @model_validator(mode="after")
    def compatible(self):
        if self.min_examples > self.max_examples:
            raise ValueError("min_examples exceeds max_examples")
        sizes = self.evaluation_sizes
        if not sizes or len(set(sizes)) != len(sizes):
            raise ValueError("Evaluation context sizes must be nonempty and unique")
        if min(sizes) < self.min_examples or max(sizes) > self.max_examples:
            raise ValueError("Evaluation sizes must be within the context range")
        return self


class Heatmap(Settings):
    strides: list[int] = Field(default_factory=lambda: [10, 20, 30])
    seed_groups: list[list[int]] = Field(
        default_factory=lambda: [[42], [43], [44], [42, 44], [43, 42], [42, 43, 44]]
    )

    @model_validator(mode="after")
    def unique(self):
        if not self.strides or min(self.strides) < 1:
            raise ValueError("Strides must be positive")
        if len(set(self.strides)) != len(self.strides):
            raise ValueError("Duplicate strides")
        groups = [tuple(sorted(g)) for g in self.seed_groups]
        if not groups or len(set(groups)) != len(groups):
            raise ValueError("Seed groups must be nonempty and distinct")
        if any(not g or len(set(g)) != len(g) for g in groups):
            raise ValueError("Each seed group must be nonempty and unique")
        return self


class WandbSettings(Settings):
    layout: Literal["legacy", "sections"] = "legacy"
    pretraining_project: str = "eagle3-generator-pretraining"
    enabled: bool = False
    mode: Literal["online", "offline"] = "offline"
    entity: str | None = None
    group: str | None = None
    name_prefix: str = ""
    log_interval: int = Field(default=1, ge=1)
    upload_artifacts: bool = False
    projects: dict[Literal["conditioning", "heatmap", "adaptation"], str] = Field(
        default_factory=lambda: {
            "conditioning": "eagle3-generator-conditioning",
            "heatmap": "eagle3-generator-heatmap",
            "adaptation": "eagle3-generator-adaptation",
        }
    )

    @model_validator(mode="after")
    def distinct_projects(self):
        if set(self.projects) != {"conditioning", "heatmap", "adaptation"}:
            raise ValueError("Provide a W&B project for each of the three experiments")
        names = [name.strip() for name in self.projects.values()]
        if not all(names) or len(set(names)) != len(names):
            raise ValueError("W&B project names must be nonempty and different")
        self.projects = dict(zip(self.projects, names, strict=True))
        self.pretraining_project = self.pretraining_project.strip()
        if not self.pretraining_project or self.pretraining_project in names:
            raise ValueError("Pretraining requires its own nonempty W&B project")
        return self


class Adapter(Settings):
    """Multi-layer adapter placement (block drafters); all fields required."""

    layers: Literal["all"] | list[int]
    head_sharing: Literal["per_module", "per_type", "per_type_bias"]
    kv_lora_path: Literal["both", "context", "block"]
    fc: bool

    @model_validator(mode="after")
    def valid_layers(self):
        if self.layers != "all" and (
            not self.layers
            or len(set(self.layers)) != len(self.layers)
            or any(layer < 0 for layer in self.layers)
        ):
            raise ValueError("Adapter layers must be 'all' or unique non-negative ids")
        return self


class ExperimentConfig(Settings):
    bank_config: Path
    additional_bank_configs: list[Path] = Field(default_factory=list)
    pretraining_subsets: list[str] | Literal["all"] | None = None
    # Explicit mixed experiment membership, including adaptation-role subsets.
    # Separate from pretraining_subsets, whose bank-only restriction stays intact.
    experiment_subsets: list[str] | None = None
    activation_local_dir: Path | None = None
    output_root: Path = Path("output/generator-math")
    staging_dir: Path = Path("/tmp/speculators-generator")  # noqa: S108
    conditioning_subset: str = "math-00001"
    bank_subset: str = "math-00000"
    transfer_seed: int = 42
    condition: Condition | None = None
    pretrained_checkpoint: Path | None = None
    seed: int = 42
    n_workers: int = Field(default=1, ge=1)
    heatmap_n_workers: int = Field(default=4, ge=1)
    device: str = "cuda"
    dtype: Literal["bfloat16", "float32"] = "bfloat16"
    factor_cache_mib: int = Field(default=256, ge=0)
    preprocessing_workers: int = Field(default=4, ge=1)
    activation_cache_gib: float = Field(default=64, ge=0)
    activation_cache_reserve_gib: float = Field(default=8, ge=0)
    activation_prefetch_workers: int = Field(default=2, ge=1)
    architecture: Architecture = Field(default_factory=Architecture)
    target_modules: list[str] | None = None
    # Required for block drafters, absent for EAGLE-3 (checked by the family).
    adapter: Adapter | None = None
    generator_dtype: Literal["float32", "bfloat16"] = "float32"
    generator_batching: bool = False
    optimization: Optimization = Field(default_factory=Optimization)
    context: Context = Field(default_factory=Context)
    heatmap: Heatmap = Field(default_factory=Heatmap)
    wandb: WandbSettings = Field(default_factory=WandbSettings)

    @model_validator(mode="after")
    def valid_target_modules(self):
        if self.target_modules is not None and (
            not self.target_modules
            or len(set(self.target_modules)) != len(self.target_modules)
            or not set(self.target_modules) <= set(ADAPTER_MODULES)
        ):
            raise ValueError("Choose unique, supported LoRA target modules")
        return self

    @model_validator(mode="after")
    def separate_subsets(self):
        if self.experiment_subsets is not None and (
            not self.experiment_subsets
            or len(set(self.experiment_subsets)) != len(self.experiment_subsets)
            or self.pretraining_subsets is not None
        ):
            raise ValueError(
                "Use unique experiment_subsets separately from pretraining_subsets"
            )
        if self.conditioning_subset == self.bank_subset:
            raise ValueError("Conditioning/adaptation and bank subsets must differ")
        if isinstance(self.pretraining_subsets, list) and (
            not self.pretraining_subsets
            or len(set(self.pretraining_subsets)) != len(self.pretraining_subsets)
        ):
            raise ValueError("Pretraining subsets must be nonempty and unique")
        if (
            self.additional_bank_configs
            and self.pretraining_subsets is None
            and self.experiment_subsets is None
        ):
            raise ValueError("Additional banks require pretraining_subsets")
        return self

    @classmethod
    def load(cls, path: Path):
        values = yaml.safe_load(path.read_text())
        # Resolve the bank reference relative to the experiment YAML. Output and
        # staging paths retain the repository's working-directory convention.
        bank_path = Path(values["bank_config"])
        if not bank_path.is_absolute():
            values["bank_config"] = path.resolve().parent / bank_path
        values["additional_bank_configs"] = [
            p if p.is_absolute() else path.resolve().parent / p
            for p in map(Path, values.get("additional_bank_configs", []))
        ]
        return cls.model_validate(values)

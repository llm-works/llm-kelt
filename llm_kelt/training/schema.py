# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-kelt Authors

"""Training schema.

Provides training hyperparameters and result tracking.
Defaults are optimized for Qwen2.5-7B-Instruct with QLoRA.
"""

from __future__ import annotations

from datetime import datetime

from appinfra import DotDict, FieldDict, field


class AdapterInfo(FieldDict):
    """Information about a registered adapter."""

    # Adapter key (unique identifier)
    key: str
    # Path to adapter directory
    path: str
    # Version identifier (YYYYMMDD-HHMMSS-md5)
    version_id: str
    # MD5 hash of adapter weights
    md5: str
    # Whether adapter is currently deployed
    deployed: bool = False
    # Human-readable description
    description: str = ""
    # Parent adapter md5 (for lineage tracking)
    parent: str | None = None


class SubmitResult(FieldDict):
    """Result of submitting a manifest."""

    # Adapter key
    adapter: str
    # When submitted
    timestamp: datetime
    # Storage location (path for file, URI for DB, etc.)
    location: str
    # Lineage commit holding the submitted set (series manifests only)
    commit: str | None = None
    # Whether the submit added the set; False when it was already in the series
    created: bool = True
    # Whether the submit started the series (series manifests only)
    root: bool = False


class ActiveSeries(FieldDict):
    """The series an adapter key serves: the series of its deployed version."""

    # Adapter key
    adapter: str
    # Series name
    series: str
    # Commit the deployed version was built from
    commit: str
    # Deployed version
    version_id: str
    # MD5 hash of the deployed weights
    md5: str


# Training hyperparameter defaults
TRAINING_DEFAULTS: DotDict = DotDict(
    num_epochs=3,
    batch_size=4,
    gradient_accumulation_steps=4,
    learning_rate=2e-4,
    warmup_ratio=0.03,
    max_seq_length=2048,
    max_grad_norm=1.0,
    logging_steps=10,
    save_steps=100,
    eval_split=0.0,
    fp16=True,
    bf16=False,
    gradient_checkpointing=True,
    seed=42,
    # NEFTune: adds noise to embeddings during training. Improves instruction following
    # and helps prevent overfitting on small datasets. None = disabled. See arXiv:2310.05914.
    neftune_noise_alpha=None,
    # SFT and prompt tuning: compute the loss on the completion only, excluding the prompt
    # tokens. False = loss on the whole sequence (prompt and completion).
    completion_only_loss=False,
    # Keyword arguments for the tokenizer's chat template on every record, e.g.
    # {"enable_thinking": False}; a record's own chat_template_kwargs update them.
    chat_template_kwargs={},
)

# Keys to persist in completed manifests for reproducibility.
# All effective training parameters (defaults + profile + user overrides) should be stored.
TRAINING_CONFIG_KEYS = tuple(TRAINING_DEFAULTS.keys())


class Adapter(FieldDict):
    """Adapter identity."""

    # MD5 hash of weights (12 char hex) - THE unique version identifier
    md5: str
    # ISO timestamp of weights file modification time
    mtime: str
    # Full path to adapter directory
    path: str


class RunResult(FieldDict):
    """Result of a training run."""

    # "completed" or "failed"
    status: str | None = None
    # When training started
    started_at: datetime
    # When training completed
    completed_at: datetime
    # HuggingFace model ID used as base
    base_model: str | None = None
    # Training method ("sft" or "dpo")
    method: str | None = None
    # Training metrics (loss, eval metrics if applicable)
    metrics: DotDict = field(default_factory=DotDict)
    # Full configuration dict used for training
    config: DotDict = field(default_factory=DotDict)
    # Total number of samples seen during training
    samples_trained: int = 0
    # Adapter identity with md5/mtime/path (None if failed)
    adapter: Adapter | None = None
    # Parent adapter this was trained from (for lineage tracking)
    parent: Adapter | None = None
    # Series and lineage commit the run built (see training/lineage.py); None for a one-off run
    series: str | None = None
    commit: str | None = None
    # Error message if status is "failed"
    error: str | None = None

    @property
    def duration_seconds(self) -> float:
        """Calculate training duration in seconds."""
        return float((self.completed_at - self.started_at).total_seconds())


class QueueStatus(FieldDict):
    """State of the latest submission for an adapter key in the training queue."""

    # Adapter key
    adapter: str
    # "pending", "running", "completed" or "failed"
    state: str
    # Manifest creation time; identifies which submission this status belongs to
    created_at: datetime | None = None
    # Training result (completed or failed), with adapter identity or error
    output: RunResult | None = None

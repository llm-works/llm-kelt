# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-kelt Authors

"""Dataset loading for TRL's SFT and DPO trainers.

Records are mapped to TRL's conversational formats: TRL applies the tokenizer's chat
template itself and knows where the completion starts, so the ``completion_only_loss``
training option can exclude the prompt tokens from the loss. A row's
``chat_template_kwargs`` are passed by TRL to the chat template for that row.
"""

import os
import re
from collections.abc import Callable, Iterable, Mapping
from itertools import islice
from pathlib import Path
from typing import Any

from appinfra.log import Logger

from ...core.export.jsonl import load_jsonl

# A completion opening with an empty think block, or closing one the prompt opened.
_EMPTY_THINK = re.compile(r"\s*(<think>\s*)?</think>")
_OPEN_THINK = re.compile(r"<think>\s*$")


def _require_mapping(value: Any) -> Mapping[str, Any]:
    """Return value, or raise if it is not a mapping."""
    if not isinstance(value, Mapping):
        raise ValueError(f"chat_template_kwargs must be a mapping, got {type(value).__name__}")
    return value


def _with_template_kwargs(
    row: dict[str, Any], record: Mapping[str, Any], defaults: Mapping[str, Any]
) -> dict[str, Any]:
    """Add to row the defaults updated by the record's own ``chat_template_kwargs``, if any."""
    kwargs = dict(_require_mapping(defaults))
    if "chat_template_kwargs" in record:
        kwargs.update(_require_mapping(record["chat_template_kwargs"]))
    if kwargs:
        row["chat_template_kwargs"] = kwargs
    return row


def _shape(kwargs: Mapping[str, Any]) -> dict[str, Any]:
    """Return each key's value type name, or for a mapping value its own shape."""
    return {
        k: _shape(v) if isinstance(v, Mapping) else type(v).__name__
        for k, v in sorted(kwargs.items())
    }


def _require_uniform_template_kwargs(rows: list[dict[str, Any]]) -> None:
    """Raise unless every row's ``chat_template_kwargs`` sets the same keys and value types.

    A dataset stores each column with one type, so a key missing from some rows would
    reach the chat template as None, and mixed value types fail to load. Scalars and
    nested mappings are compared; list values are left to the dataset's type inference.
    """
    if not rows:
        return
    first = _shape(rows[0].get("chat_template_kwargs", {}))
    for i, row in enumerate(rows[1:], start=1):
        shape = _shape(row.get("chat_template_kwargs", {}))
        if shape != first:
            raise ValueError(
                "chat_template_kwargs must set the same keys and value types in every record: "
                f"record 0 sets {first}, record {i} sets {shape}"
            )


def to_prompt_completion(
    record: dict[str, Any], template_kwargs: Mapping[str, Any]
) -> dict[str, Any]:
    """Map an SFT record to TRL's conversational prompt-completion format.

    The user turn is ``instruction`` (or ``prompt``), followed by ``input`` after a blank
    line when present. The assistant turn is ``output`` (or ``response``), with
    ``reasoning`` as its ``reasoning_content`` when present. ``template_kwargs`` are the
    defaults the record's own ``chat_template_kwargs`` update.

    Raises:
        ValueError: If the record still references a template, is missing required fields,
            or has ``chat_template_kwargs`` that are not a mapping.
    """
    if "template" in record:
        raise ValueError(
            f"SFT record references template {record['template']!r} but was not rendered; "
            "templated records must be rendered from the manifest's templates before training"
        )
    instruction = record.get("instruction") or record.get("prompt", "")
    if not instruction:
        raise ValueError("SFT record missing 'instruction' or 'prompt' field")
    output = record.get("output") or record.get("response", "")
    if not output:
        raise ValueError("SFT record missing 'output' or 'response' field")
    input_text = record.get("input", "")
    user_content = f"{instruction}\n\n{input_text}" if input_text else instruction
    reply: dict[str, str] = {"role": "assistant", "content": output}
    if record.get("reasoning"):
        reply["reasoning_content"] = record["reasoning"]
    row = {"prompt": [{"role": "user", "content": user_content}], "completion": [reply]}
    return _with_template_kwargs(row, record, template_kwargs)


def to_preference(record: dict[str, Any], template_kwargs: Mapping[str, Any]) -> dict[str, Any]:
    """Map a DPO record to TRL's conversational preference format.

    ``prompt`` becomes the user turn, ``chosen`` and ``rejected`` one assistant turn each.
    ``template_kwargs`` are the defaults the record's own ``chat_template_kwargs`` update.
    """
    row = {
        "prompt": [{"role": "user", "content": record["prompt"]}],
        "chosen": [{"role": "assistant", "content": record["chosen"]}],
        "rejected": [{"role": "assistant", "content": record["rejected"]}],
    }
    return _with_template_kwargs(row, record, template_kwargs)


def _load(
    data_path: Path,
    eval_split: float,
    chat_template_kwargs: Mapping[str, Any],
    to_row: Callable[[dict[str, Any], Mapping[str, Any]], dict[str, Any]],
) -> tuple[Any, Any | None]:
    """Load JSONL records through to_row and optionally split off an eval set."""
    from datasets import Dataset

    records = load_jsonl(data_path)
    if not records:
        raise ValueError(f"No records found in {data_path}")

    rows = [to_row(r, chat_template_kwargs) for r in records]
    _require_uniform_template_kwargs(rows)
    dataset = Dataset.from_list(rows)

    if eval_split > 0:
        if int(len(dataset) * (1 - eval_split)) < 1:
            return dataset, None
        split = dataset.train_test_split(test_size=eval_split, seed=42)
        return split["train"], split["test"]

    return dataset, None


def load_sft_dataset(
    data_path: Path, eval_split: float, chat_template_kwargs: Mapping[str, Any]
) -> tuple[Any, Any | None]:
    """Load SFT records from a JSONL file and optionally split off an eval set.

    Returns:
        (train_dataset, eval_dataset) as ``datasets.Dataset``; eval_dataset is None when
        eval_split is 0 or would leave no training records.
    """
    return _load(data_path, eval_split, chat_template_kwargs, to_prompt_completion)


def load_dpo_dataset(
    data_path: Path, eval_split: float, chat_template_kwargs: Mapping[str, Any]
) -> tuple[Any, Any | None]:
    """Load DPO preference pairs from a JSONL file, split as ``load_sft_dataset`` does."""
    return _load(data_path, eval_split, chat_template_kwargs, to_preference)


def _render(tokenizer: Any, row: Mapping[str, Any], completion_key: str) -> tuple[str, str]:
    """Render row and return its prompt and the text after it, split where TRL splits."""
    kwargs = row.get("chat_template_kwargs") or {}
    prompt = tokenizer.apply_chat_template(
        row["prompt"], tokenize=False, add_generation_prompt=True, **kwargs
    )
    full = tokenizer.apply_chat_template(
        row["prompt"] + row[completion_key], tokenize=False, **kwargs
    )
    return prompt, full[len(os.path.commonprefix([prompt, full])) :]


def count_empty_think(
    tokenizer: Any, rows: Iterable[Mapping[str, Any]], completion_key: str
) -> int:
    """Count rows whose rendered completion starts by opening or closing an empty think block."""
    found = 0
    for row in rows:
        prompt, completion = _render(tokenizer, row, completion_key)
        match = _EMPTY_THINK.match(completion)
        if match and (match.group(1) or _OPEN_THINK.search(prompt)):
            found += 1
    return found


def warn_empty_think(
    lg: Logger,
    tokenizer: Any,
    rows: Iterable[Mapping[str, Any]],
    completion_key: str,
    remedy: str,
    sample: int = 100,
) -> None:
    """Warn when the first ``sample`` rows train the model to close an empty think block.

    ``remedy`` names the fixes the calling trainer supports, for the warning's extra.
    """
    if not getattr(tokenizer, "chat_template", None):
        return
    checked = list(islice(rows, sample))
    found = count_empty_think(tokenizer, checked, completion_key)
    if found:
        lg.warning(
            "completions start with an empty think block: training teaches the model to skip "
            "thinking",
            extra={"records": found, "checked": len(checked), "remedy": remedy},
        )


def require_chat_template(tokenizer: Any, base_model: str) -> None:
    """Raise if the tokenizer has no chat template (needed to render conversational data)."""
    if not getattr(tokenizer, "chat_template", None):
        raise ValueError(
            f"Tokenizer for {base_model} lacks chat_template. "
            "SFT training requires a model with chat template support for proper EOS learning."
        )

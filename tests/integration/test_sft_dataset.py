# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-kelt Authors

"""SFT datasets loaded from files."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from llm_kelt.training.runtime.dataset import load_dpo_dataset, load_sft_dataset


def _turns(user: str, assistant: str) -> dict:
    return {
        "prompt": [{"role": "user", "content": user}],
        "completion": [{"role": "assistant", "content": assistant}],
    }


class TestLoadSftDataset:
    @pytest.fixture(autouse=True)
    def _require_datasets(self):
        pytest.importorskip("datasets")

    def _write(self, tmp_path: Path, records: list[dict]) -> Path:
        path = tmp_path / "data.jsonl"
        path.write_text("".join(json.dumps(r) + "\n" for r in records) + "\n", encoding="utf-8")
        return path

    def test_loads_conversational_records(self, tmp_path: Path):
        path = self._write(tmp_path, [{"instruction": "foo", "output": "bar"}])
        train, eval_ds = load_sft_dataset(path, eval_split=0.0, chat_template_kwargs={})
        assert eval_ds is None
        assert train[0] == _turns("foo", "bar")

    def test_eval_split(self, tmp_path: Path):
        path = self._write(tmp_path, [{"instruction": f"q{i}", "output": "a"} for i in range(10)])
        train, eval_ds = load_sft_dataset(path, eval_split=0.2, chat_template_kwargs={})
        assert len(train) == 8
        assert len(eval_ds) == 2

    def test_eval_split_leaving_no_training_data_is_skipped(self, tmp_path: Path):
        path = self._write(tmp_path, [{"instruction": "foo", "output": "bar"}])
        train, eval_ds = load_sft_dataset(path, eval_split=0.5, chat_template_kwargs={})
        assert len(train) == 1
        assert eval_ds is None

    def test_empty_file_raises(self, tmp_path: Path):
        path = self._write(tmp_path, [])
        with pytest.raises(ValueError, match="No records found"):
            load_sft_dataset(path, eval_split=0.0, chat_template_kwargs={})

    def test_chat_template_kwargs_in_every_row(self, tmp_path: Path):
        records = [
            {"instruction": "foo", "output": "bar"},
            {"instruction": "baz", "output": "qux", "chat_template_kwargs": {"a": True}},
        ]
        path = self._write(tmp_path, records)
        train, _ = load_sft_dataset(path, eval_split=0.0, chat_template_kwargs={"a": False})
        assert [row["chat_template_kwargs"] for row in train] == [{"a": False}, {"a": True}]

    def test_chat_template_kwargs_with_different_keys_raise(self, tmp_path: Path):
        records = [
            {"instruction": "foo", "output": "bar"},
            {"instruction": "baz", "output": "qux", "chat_template_kwargs": {"a": True}},
        ]
        path = self._write(tmp_path, records)
        with pytest.raises(ValueError, match="same keys and value types in every record"):
            load_sft_dataset(path, eval_split=0.0, chat_template_kwargs={})


class TestLoadDpoDataset:
    @pytest.fixture(autouse=True)
    def _require_datasets(self):
        pytest.importorskip("datasets")

    def _write(self, tmp_path: Path, records: list[dict]) -> Path:
        path = tmp_path / "pairs.jsonl"
        path.write_text("".join(json.dumps(r) + "\n" for r in records) + "\n", encoding="utf-8")
        return path

    def test_loads_preference_pairs(self, tmp_path: Path):
        path = self._write(tmp_path, [{"prompt": "foo", "chosen": "good", "rejected": "bad"}])
        train, eval_ds = load_dpo_dataset(path, eval_split=0.0, chat_template_kwargs={"a": False})
        assert eval_ds is None
        assert train[0]["chosen"] == [{"role": "assistant", "content": "good"}]
        assert train[0]["chat_template_kwargs"] == {"a": False}

    def test_eval_split_leaving_no_training_data_is_skipped(self, tmp_path: Path):
        path = self._write(tmp_path, [{"prompt": "foo", "chosen": "good", "rejected": "bad"}])
        train, eval_ds = load_dpo_dataset(path, eval_split=0.5, chat_template_kwargs={})
        assert len(train) == 1
        assert eval_ds is None

    def test_empty_file_raises(self, tmp_path: Path):
        path = self._write(tmp_path, [])
        with pytest.raises(ValueError, match="No records found"):
            load_dpo_dataset(path, eval_split=0.0, chat_template_kwargs={})


def test_sft_trainer_logs_records_with_reasoning(tmp_path: Path):
    """The run log says how many records train a reasoning trace."""
    pytest.importorskip("datasets")
    from llm_kelt.training.runtime.lora import Trainer

    records = [
        {"instruction": "foo", "output": "bar", "reasoning": "think"},
        {"instruction": "baz", "output": "qux"},
    ]
    path = tmp_path / "data.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    lg = MagicMock()
    trainer = Trainer(
        lg=lg,
        data_path=path,
        output_dir=tmp_path / "out",
        base_model="org/model-7b",
        training_config={"lora_profile": "small"},
    )
    trainer._load_data()
    calls = [c for c in lg.info.call_args_list if "reasoning" in c.args[0]]
    assert len(calls) == 1
    assert calls[0].kwargs["extra"] == {"records": 1}


@pytest.mark.parametrize("method", ["sft", "dpo"])
def test_trainer_applies_configured_chat_template_kwargs(lg, tmp_path: Path, method):
    """The training config's chat_template_kwargs reach every loaded row."""
    pytest.importorskip("datasets")
    if method == "sft":
        from llm_kelt.training.runtime.lora import Trainer

        record = {"instruction": "foo", "output": "bar"}
    else:
        from llm_kelt.training.runtime.dpo import Trainer

        record = {"prompt": "foo", "chosen": "good", "rejected": "bad"}
    path = tmp_path / "data.jsonl"
    path.write_text(json.dumps(record) + "\n", encoding="utf-8")
    trainer = Trainer(
        lg=lg,
        data_path=path,
        output_dir=tmp_path / "out",
        base_model="org/model-7b",
        training_config={"lora_profile": "small", "chat_template_kwargs": {"a": False}},
    )
    trainer._load_data()
    assert trainer.train_dataset[0]["chat_template_kwargs"] == {"a": False}
    assert trainer._training_summary()["chat_template_kwargs"] == {"a": False}

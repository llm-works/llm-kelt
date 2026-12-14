# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-kelt Authors

"""Unit tests for SFT dataset loading (TRL conversational prompt-completion format)."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from llm_kelt.training.runtime.dataset import (
    _require_uniform_template_kwargs,
    count_empty_think,
    to_prompt_completion,
    warn_empty_think,
)
from llm_kelt.training.schema import TRAINING_DEFAULTS


def _turns(user: str, assistant: str) -> dict:
    return {
        "prompt": [{"role": "user", "content": user}],
        "completion": [{"role": "assistant", "content": assistant}],
    }


class TestToPromptCompletion:
    def test_instruction_and_output(self):
        record = {"instruction": "foo", "output": "bar"}
        assert to_prompt_completion(record, {}) == _turns("foo", "bar")

    def test_input_appended_after_blank_line(self):
        record = {"instruction": "foo", "input": "baz", "output": "bar"}
        assert to_prompt_completion(record, {}) == _turns("foo\n\nbaz", "bar")

    def test_prompt_and_response_aliases(self):
        record = {"prompt": "foo", "response": "bar"}
        assert to_prompt_completion(record, {}) == _turns("foo", "bar")

    def test_extra_fields_dropped(self):
        record = {"instruction": "foo", "output": "bar", "weight": 2.0, "meta": {"id": 1}}
        assert to_prompt_completion(record, {}) == _turns("foo", "bar")

    def test_unrendered_template_raises(self):
        with pytest.raises(ValueError, match="was not rendered"):
            to_prompt_completion({"template": "abc", "slots": {}, "output": "bar"}, {})

    def test_missing_instruction_raises(self):
        with pytest.raises(ValueError, match="missing 'instruction' or 'prompt'"):
            to_prompt_completion({"output": "bar"}, {})

    def test_missing_output_raises(self):
        with pytest.raises(ValueError, match="missing 'output' or 'response'"):
            to_prompt_completion({"instruction": "foo"}, {})


class TestChatTemplateKwargs:
    def test_record_kwargs_passed_through(self):
        record = {"instruction": "foo", "output": "bar", "chat_template_kwargs": {"a": False}}
        row = to_prompt_completion(record, {})
        assert row == {**_turns("foo", "bar"), "chat_template_kwargs": {"a": False}}

    def test_defaults_apply_and_record_overrides_per_key(self):
        record = {"instruction": "foo", "output": "bar", "chat_template_kwargs": {"a": True}}
        row = to_prompt_completion(record, {"a": False, "b": 1})
        assert row["chat_template_kwargs"] == {"a": True, "b": 1}

    def test_defaults_alone(self):
        row = to_prompt_completion({"instruction": "foo", "output": "bar"}, {"a": False})
        assert row["chat_template_kwargs"] == {"a": False}

    @pytest.mark.parametrize("value", ["a=false", ["a"], None])
    def test_record_kwargs_not_a_mapping_raises(self, value):
        record = {"instruction": "foo", "output": "bar", "chat_template_kwargs": value}
        with pytest.raises(ValueError, match="chat_template_kwargs must be a mapping"):
            to_prompt_completion(record, {})

    def test_defaults_not_a_mapping_raises(self):
        with pytest.raises(ValueError, match="chat_template_kwargs must be a mapping"):
            to_prompt_completion({"instruction": "foo", "output": "bar"}, "a=false")

    def test_same_keys_in_every_row_pass(self):
        rows = [{"chat_template_kwargs": {"a": False}}, {"chat_template_kwargs": {"a": True}}]
        _require_uniform_template_kwargs(rows)
        _require_uniform_template_kwargs([{}, {}])

    @pytest.mark.parametrize(
        "second",
        [{}, {"chat_template_kwargs": {"b": 1}}, {"chat_template_kwargs": {"a": 1, "b": 1}}],
    )
    def test_different_keys_raise(self, second):
        rows = [{"chat_template_kwargs": {"a": False}}, second]
        with pytest.raises(ValueError, match="in every record.*record 1"):
            _require_uniform_template_kwargs(rows)

    @pytest.mark.parametrize(
        ("first", "second"),
        [
            ({"a": False}, {"a": 0}),
            ({"a": False}, {"a": None}),
            ({"a": {"x": 1}}, {"a": {"y": 1}}),
        ],
    )
    def test_different_value_types_raise(self, first, second):
        rows = [{"chat_template_kwargs": first}, {"chat_template_kwargs": second}]
        with pytest.raises(ValueError, match="in every record.*record 1"):
            _require_uniform_template_kwargs(rows)

    def test_same_nested_shape_passes(self):
        rows = [
            {"chat_template_kwargs": {"a": {"x": 1}}},
            {"chat_template_kwargs": {"a": {"x": 2}}},
        ]
        _require_uniform_template_kwargs(rows)


class TestReasoning:
    def test_reasoning_becomes_reasoning_content(self):
        record = {"instruction": "foo", "output": "bar", "reasoning": "think"}
        completion = to_prompt_completion(record, {})["completion"]
        assert completion == [{"role": "assistant", "content": "bar", "reasoning_content": "think"}]

    def test_empty_reasoning_left_out(self):
        record = {"instruction": "foo", "output": "bar", "reasoning": ""}
        assert to_prompt_completion(record, {}) == _turns("foo", "bar")


class _ThinkingTemplate:
    """Tokenizer stub rendering like a Qwen thinking template."""

    chat_template = "stub"

    def __init__(self, thinking: bool = True) -> None:
        self._thinking = thinking

    def apply_chat_template(
        self, messages, tokenize, add_generation_prompt=False, enable_thinking=True
    ):
        assert tokenize is False
        text = "".join(f"<{m['role']}>{m['content']}</{m['role']}>" for m in messages[:1])
        open_think = "<think>\n" if self._thinking else ""
        empty_think = "<think>\n\n</think>\n\n" if self._thinking else ""
        if add_generation_prompt:
            return text + "<assistant>" + (open_think if enable_thinking else empty_think)
        reply = messages[1]
        if not self._thinking:
            return text + f"<assistant>{reply['content']}</assistant>"
        think = reply.get("reasoning_content") or ""
        return text + f"<assistant><think>\n{think}\n</think>\n\n{reply['content']}</assistant>"


class TestCountEmptyThink:
    def _rows(self, **extra) -> list[dict]:
        return [{**_turns("foo", "bar"), **extra}] * 3

    def test_counts_completions_opening_with_empty_think(self):
        assert count_empty_think(_ThinkingTemplate(), self._rows(), "completion") == 3

    def test_thinking_off_counts_none(self):
        rows = self._rows(chat_template_kwargs={"enable_thinking": False})
        assert count_empty_think(_ThinkingTemplate(), rows, "completion") == 0

    def test_reasoning_counts_none(self):
        row = to_prompt_completion({"instruction": "foo", "output": "bar", "reasoning": "x"}, {})
        assert count_empty_think(_ThinkingTemplate(), [row], "completion") == 0

    def test_template_without_thinking_counts_none(self):
        assert count_empty_think(_ThinkingTemplate(thinking=False), self._rows(), "completion") == 0

    def test_completion_key_selects_the_turn(self):
        turns = _turns("foo", "bar")
        rows = [{"prompt": turns["prompt"], "chosen": turns["completion"]}]
        assert count_empty_think(_ThinkingTemplate(), rows, "chosen") == 1


class TestWarnEmptyThink:
    def test_warns_with_count_and_remedy(self):
        lg = MagicMock()
        rows = [_turns("foo", "bar")] * 3
        warn_empty_think(lg, _ThinkingTemplate(), rows, "completion", remedy="fix it")
        lg.warning.assert_called_once()
        assert lg.warning.call_args.kwargs["extra"] == {
            "records": 3,
            "checked": 3,
            "remedy": "fix it",
        }

    def test_checks_a_sample(self):
        lg = MagicMock()
        rows = [_turns("foo", "bar")] * 5
        warn_empty_think(lg, _ThinkingTemplate(), rows, "completion", remedy="x", sample=2)
        assert lg.warning.call_args.kwargs["extra"]["checked"] == 2

    def test_silent_when_none_found(self):
        lg = MagicMock()
        rows = [{**_turns("foo", "bar"), "chat_template_kwargs": {"enable_thinking": False}}]
        warn_empty_think(lg, _ThinkingTemplate(), rows, "completion", remedy="x")
        lg.warning.assert_not_called()

    def test_silent_without_chat_template(self):
        lg = MagicMock()
        tokenizer = MagicMock(chat_template=None)
        warn_empty_think(lg, tokenizer, [_turns("foo", "bar")], "completion", remedy="x")
        lg.warning.assert_not_called()
        tokenizer.apply_chat_template.assert_not_called()


def test_empty_think_remedy_offers_reasoning_only_for_sft():
    """DPO trains on BaseTrainer's remedy; SFT trainers add the reasoning field."""
    from llm_kelt.training.runtime.base import BaseTrainer, SFTBase

    assert "chat_template_kwargs" in BaseTrainer.EMPTY_THINK_REMEDY
    assert "reasoning" not in BaseTrainer.EMPTY_THINK_REMEDY
    assert "completion_only_loss" not in BaseTrainer.EMPTY_THINK_REMEDY
    assert "chat_template_kwargs" in SFTBase.EMPTY_THINK_REMEDY
    assert "reasoning" in SFTBase.EMPTY_THINK_REMEDY
    # SFT trains on the prompt too unless completion_only_loss is on
    assert "completion_only_loss: true" in SFTBase.EMPTY_THINK_REMEDY


def test_completion_only_loss_defaults_off():
    assert TRAINING_DEFAULTS.completion_only_loss is False


def test_chat_template_kwargs_defaults_empty():
    assert TRAINING_DEFAULTS.chat_template_kwargs == {}


@pytest.mark.integration
@pytest.mark.parametrize("override", [None, True])
def test_completion_only_loss_reaches_sft_config(lg, tmp_path: Path, override):
    """The trainer passes the configured (default: off) completion_only_loss to TRL."""
    pytest.importorskip("trl")
    from llm_kelt.training.runtime.lora import Trainer

    overrides = {"lora_profile": "small"}
    if override is not None:
        overrides["completion_only_loss"] = override
    trainer = Trainer(
        lg=lg,
        data_path=tmp_path / "data.jsonl",
        output_dir=tmp_path / "out",
        base_model="org/model-7b",
        training_config=overrides,
    )
    trainer.train_dataset = [{}] * 4
    assert trainer._create_training_args().completion_only_loss is (override is True)

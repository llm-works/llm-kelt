# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-kelt Authors

"""Unit tests for DPO record conversion (TRL conversational preference format)."""

from __future__ import annotations

import pytest

from llm_kelt.training.runtime.dpo import _to_chat_format


def _pair(**extra) -> dict:
    return {
        "prompt": [{"role": "user", "content": "foo"}],
        "chosen": [{"role": "assistant", "content": "good"}],
        "rejected": [{"role": "assistant", "content": "bad"}],
        **extra,
    }


class TestToChatFormat:
    def test_prompt_chosen_rejected(self):
        record = {"prompt": "foo", "chosen": "good", "rejected": "bad", "meta": 1}
        assert _to_chat_format(record, {}) == _pair()

    def test_record_kwargs_override_defaults(self):
        record = {
            "prompt": "foo",
            "chosen": "good",
            "rejected": "bad",
            "chat_template_kwargs": {"a": True},
        }
        row = _to_chat_format(record, {"a": False, "b": 1})
        assert row == _pair(chat_template_kwargs={"a": True, "b": 1})

    def test_record_kwargs_not_a_mapping_raises(self):
        record = {"prompt": "foo", "chosen": "good", "rejected": "bad", "chat_template_kwargs": 1}
        with pytest.raises(ValueError, match="chat_template_kwargs must be a mapping"):
            _to_chat_format(record, {})

"""T1507: Resilience, boundary-value, and malformed-input tests for convert.config."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from types import MappingProxyType
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "python"))

from convert.config import (
    check_config,
    checkpoint_header,
    load_config_json,
    normalize,
    resolved_config_defaults,
    yarn_attention,
    yarn_contexts,
)


def _valid_llama(**overrides: Any) -> dict[str, Any]:
    cfg: dict[str, Any] = {
        "model_type": "llama",
        "hidden_size": 512,
        "intermediate_size": 1024,
        "num_hidden_layers": 4,
        "num_attention_heads": 8,
        "num_key_value_heads": 4,
        "vocab_size": 32000,
        "max_position_embeddings": 4096,
    }
    cfg.update(overrides)
    return cfg


class TestLoadConfigJson:
    def test_valid_str_and_bytes(self) -> None:
        raw = json.dumps(_valid_llama())
        assert load_config_json(raw) == _valid_llama()
        assert load_config_json(raw.encode("utf-8")) == _valid_llama()
        assert load_config_json(bytearray(raw.encode("utf-8"))) == _valid_llama()

    @pytest.mark.parametrize(
        "bad_payload",
        [
            "",
            "{",
            '{"model_type": "llama",}',
            b"\xff\xfe\x00",
            "[]",
            "null",
            '"llama"',
            "123",
            '{"rope_theta": NaN}',
            '{"rope_theta": Infinity}',
            '{"rope_theta": -Infinity}',
        ],
    )
    def test_malformed_json_rejected(self, bad_payload: Any) -> None:
        with pytest.raises(ValueError, match="cannot be converted"):
            load_config_json(bad_payload)

    @pytest.mark.parametrize("bad_type", [None, 123, ["a"], {"a": 1}])
    def test_non_text_payload_rejected(self, bad_type: Any) -> None:
        with pytest.raises(ValueError, match="str or bytes"):
            load_config_json(bad_type)


class TestMalformedRootStructures:
    @pytest.mark.parametrize("bad_root", [None, [], "llama", 42, True, {1: "bad"}])
    def test_non_dict_or_non_string_keys_rejected_across_entrypoints(self, bad_root: Any) -> None:
        with pytest.raises(ValueError, match="config.json"):
            normalize(bad_root)
        with pytest.raises(ValueError, match="config.json"):
            yarn_contexts(bad_root)
        with pytest.raises(ValueError, match="config.json"):
            yarn_attention(bad_root)
        with pytest.raises(ValueError, match="config.json"):
            check_config(bad_root)
        with pytest.raises(ValueError, match="config.json"):
            checkpoint_header(bad_root, {}, 512)
        with pytest.raises(ValueError, match="config.json"):
            resolved_config_defaults(bad_root)

    def test_readonly_mapping_accepted(self) -> None:
        frozen = MappingProxyType(_valid_llama())
        norm = normalize(frozen)
        check_config(norm)
        assert checkpoint_header(frozen, {}, 1024) == (512, 1024, 4, 8, 4, 32000, 1024)


class TestDimensionAndFieldBoundaries:
    @pytest.mark.parametrize(
        "key",
        [
            "hidden_size",
            "intermediate_size",
            "num_hidden_layers",
            "num_attention_heads",
            "vocab_size",
            "max_position_embeddings",
        ],
    )
    @pytest.mark.parametrize("bad_val", [0, -1, -1024, True, False, 1.5, "512", None, [512]])
    def test_invalid_required_dimensions_rejected(self, key: str, bad_val: Any) -> None:
        cfg = _valid_llama(**{key: bad_val})
        with pytest.raises(ValueError, match=key):
            check_config(cfg)

    def test_missing_required_dimension_rejected(self) -> None:
        cfg = _valid_llama()
        del cfg["vocab_size"]
        with pytest.raises(ValueError, match="vocab_size"):
            check_config(cfg)

    @pytest.mark.parametrize("bad_kv", [0, -2, True, False, 3, 16, None, "4", [4]])
    def test_invalid_num_key_value_heads_rejected(self, bad_kv: Any) -> None:
        cfg = _valid_llama(num_key_value_heads=bad_kv)
        with pytest.raises(ValueError, match="attention heads"):
            check_config(cfg)

    @pytest.mark.parametrize("bad_hd", [0, -64, 63, 64.0, True, False, "64"])
    def test_invalid_head_dim_rejected(self, bad_hd: Any) -> None:
        cfg = _valid_llama(head_dim=bad_hd)
        with pytest.raises(ValueError, match="head_dim"):
            check_config(cfg)

    @pytest.mark.parametrize("bad_tie", ["false", "true", 1, 0, []])
    def test_invalid_tie_word_embeddings_rejected(self, bad_tie: Any) -> None:
        cfg = _valid_llama(tie_word_embeddings=bad_tie)
        with pytest.raises(ValueError, match="tie_word_embeddings"):
            check_config(cfg)


class TestMalformedRopeAndYarn:
    @pytest.mark.parametrize("bad_rope_params", ["default", [1, 2], 42, True])
    def test_malformed_rope_parameters_rejected(self, bad_rope_params: Any) -> None:
        cfg = normalize(_valid_llama(rope_parameters=bad_rope_params))
        with pytest.raises(ValueError, match="rope_parameters"):
            check_config(cfg)

    def test_non_string_keys_in_rope_parameters_rejected(self) -> None:
        with pytest.raises(ValueError, match="rope_parameters"):
            normalize(_valid_llama(rope_parameters={1: "yarn"}))

    @pytest.mark.parametrize("bad_scaling", ["linear", ["yarn"], 123, True, {1: "yarn"}])
    def test_malformed_rope_scaling_rejected_without_attribute_error(self, bad_scaling: Any) -> None:
        cfg = _valid_llama(rope_scaling=bad_scaling)
        with pytest.raises(ValueError, match="rope_scaling"):
            check_config(cfg)

    @pytest.mark.parametrize("bad_kind", [["yarn"], 123, None, "unsupported_kind"])
    def test_invalid_rope_scaling_kind_rejected(self, bad_kind: Any) -> None:
        cfg = _valid_llama(rope_scaling={"rope_type": bad_kind})
        with pytest.raises(ValueError, match="RoPE scaling"):
            check_config(cfg)

    @pytest.mark.parametrize("bad_factor", [True, False, 0, -2.0, math.nan, math.inf, -math.inf, "4.0", None])
    def test_yarn_invalid_factor_rejected(self, bad_factor: Any) -> None:
        cfg = _valid_llama(
            rope_scaling={"rope_type": "yarn", "factor": bad_factor, "original_max_position_embeddings": 1024}
        )
        with pytest.raises(ValueError, match="yarn RoPE scaling"):
            check_config(cfg)

    @pytest.mark.parametrize("bad_orig", [True, False, 0, -1024, math.nan, math.inf, "1024", None])
    def test_yarn_invalid_original_context_rejected(self, bad_orig: Any) -> None:
        cfg = _valid_llama(
            rope_scaling={"rope_type": "yarn", "factor": 4.0, "original_max_position_embeddings": bad_orig}
        )
        with pytest.raises(ValueError, match="yarn RoPE scaling"):
            check_config(cfg)

    @pytest.mark.parametrize("field", ["attention_factor", "mscale", "mscale_all_dim", "beta_fast", "beta_slow"])
    @pytest.mark.parametrize("bad_val", [math.nan, math.inf, -math.inf, -0.5, True, False, "1.0"])
    def test_yarn_optional_numeric_fields_reject_non_finite_negative_and_bool(
        self, field: str, bad_val: Any
    ) -> None:
        cfg = _valid_llama(
            rope_scaling={
                "rope_type": "yarn",
                "factor": 4.0,
                "original_max_position_embeddings": 1024,
                field: bad_val,
            }
        )
        with pytest.raises(ValueError, match=field):
            check_config(cfg)

    @pytest.mark.parametrize("bad_truncate", [1, 0, "true", []])
    def test_yarn_truncate_must_be_bool(self, bad_truncate: Any) -> None:
        cfg = _valid_llama(
            rope_scaling={
                "rope_type": "yarn",
                "factor": 4.0,
                "original_max_position_embeddings": 1024,
                "truncate": bad_truncate,
            }
        )
        with pytest.raises(ValueError, match="truncate"):
            check_config(cfg)

    def test_yarn_contexts_and_attention_guard_against_float_overflow(self) -> None:
        overflow_ctx = _valid_llama(
            max_position_embeddings=sys.float_info.max,
            rope_scaling={"rope_type": "yarn", "factor": None, "original_max_position_embeddings": 1e-308},
        )
        out_ctx = yarn_contexts(overflow_ctx)
        assert out_ctx["rope_scaling"]["factor"] is None

        overflow_attn = _valid_llama(
            rope_scaling={
                "rope_type": "yarn",
                "factor": 4.0,
                "original_max_position_embeddings": 1024,
                "attn_factor": sys.float_info.max,
            }
        )
        out_attn = yarn_attention(overflow_attn)
        assert "attention_factor" not in out_attn["rope_scaling"]


class TestCheckpointHeaderResilience:
    @pytest.mark.parametrize("bad_seq", [0, -1, True, False, 128.5, "512", None])
    def test_invalid_max_seq_len_rejected(self, bad_seq: Any) -> None:
        with pytest.raises(ValueError, match="max_seq_len"):
            checkpoint_header(_valid_llama(), {}, bad_seq)

    def test_missing_dimension_in_checkpoint_header_raises_value_error(self) -> None:
        cfg = _valid_llama()
        del cfg["hidden_size"]
        with pytest.raises(ValueError, match="hidden_size"):
            checkpoint_header(cfg, {}, 512)

    def test_valid_checkpoint_header_tied_and_untied(self) -> None:
        cfg_untied = _valid_llama(tie_word_embeddings=False)
        assert checkpoint_header(cfg_untied, {"lm_head.weight"}, 2048) == (512, 1024, 4, 8, 4, -32000, 2048)
        assert checkpoint_header(cfg_untied, set(), 8192) == (512, 1024, 4, 8, 4, 32000, 4096)

        cfg_tied = _valid_llama(tie_word_embeddings=True)
        assert checkpoint_header(cfg_tied, {"lm_head.weight"}, 2048) == (512, 1024, 4, 8, 4, 32000, 2048)

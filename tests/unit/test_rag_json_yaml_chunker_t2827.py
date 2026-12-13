"""T2827: Unit tests for JSON / YAML config path-hierarchy preserving chunking."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "python"))

from engine.structured_doc import chunk_config_paths


def test_chunk_config_paths_nested_json() -> None:
    cfg = {
        "server": {
            "host": "0.0.0.0",
            "port": 8443,
            "tls": {
                "enabled": True,
                "cert": "/etc/ssl/cert.pem",
                "key": "/etc/ssl/key.pem",
            },
        },
        "logging": {"level": "info"},
    }
    chunks = chunk_config_paths(json.dumps(cfg), max_chars=800)
    assert len(chunks) == 1
    out = chunks[0]
    assert "server.host: 0.0.0.0" in out
    assert "server.port: 8443" in out
    assert "server.tls.enabled: true" in out
    assert "server.tls.cert: /etc/ssl/cert.pem" in out
    assert "server.tls.key: /etc/ssl/key.pem" in out
    assert "logging.level: info" in out


def test_chunk_config_paths_nested_yaml_and_lists() -> None:
    yaml_text = """
    ---
    # Service configuration
    server:
      host: 127.0.0.1
      tls:
        cert: "/etc/ssl/site.crt" # inline comment
        strict: false
    items:
      - name: alpha
        replicas: 2
      - name: beta
        replicas: 4
    tags: [wasm, "webgpu"]
    empty_map: {}
    """
    chunks = chunk_config_paths(yaml_text, fmt="yaml", max_chars=800)
    assert len(chunks) == 1
    out = chunks[0]
    assert "server.host: 127.0.0.1" in out
    assert "server.tls.cert: /etc/ssl/site.crt" in out
    assert "server.tls.strict: false" in out
    assert "items[0].name: alpha" in out
    assert "items[0].replicas: 2" in out
    assert "items[1].name: beta" in out
    assert "items[1].replicas: 4" in out
    assert "tags[0]: wasm" in out
    assert "tags[1]: webgpu" in out
    assert "empty_map: {}" in out


def test_chunk_config_paths_splits_large_config_and_preserves_paths() -> None:
    cfg = {
        "cluster": {
            "nodes": [
                {"name": f"worker-{i}", "endpoint": f"https://node-{i}.internal.example:9000/v1"}
                for i in range(12)
            ]
        }
    }
    chunks = chunk_config_paths(json.dumps(cfg), fmt="json", max_chars=140)
    assert len(chunks) > 3
    joined = "\n".join(chunks)
    for idx in range(12):
        assert f"cluster.nodes[{idx}].name: worker-{idx}" in joined
        assert f"cluster.nodes[{idx}].endpoint: https://node-{idx}.internal.example:9000/v1" in joined
    for chunk in chunks:
        assert len(chunk) <= 140
        for line in chunk.splitlines():
            assert line.startswith("cluster.nodes[")


def test_chunk_config_paths_splits_oversized_scalar_with_path_prefix() -> None:
    long_cert = "A" * 150
    cfg = {"server": {"tls": {"cert": long_cert}}}
    chunks = chunk_config_paths(json.dumps(cfg), max_chars=60)
    assert len(chunks) >= 3
    for chunk in chunks:
        assert chunk.startswith("server.tls.cert: ")
        assert len(chunk) <= 60
    reconstructed = "".join(chunk.removeprefix("server.tls.cert: ") for chunk in chunks)
    assert reconstructed == long_cert


def test_chunk_config_paths_empty_and_invalid_inputs() -> None:
    assert chunk_config_paths("") == []
    assert chunk_config_paths("   \n# comment only\n---\n") == []
    assert chunk_config_paths("{}") == []
    assert chunk_config_paths("[]") == []

    with pytest.raises(TypeError, match="text must be a str"):
        chunk_config_paths(123)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="max_chars must be a positive int"):
        chunk_config_paths("a: 1", max_chars=0)

    with pytest.raises(ValueError, match="unsupported config format"):
        chunk_config_paths("a: 1", fmt="toml")

    with pytest.raises(ValueError, match="invalid JSON config"):
        chunk_config_paths("{bad json", fmt="json")

    with pytest.raises(ValueError, match="tabs are not allowed"):
        chunk_config_paths("server:\n\tport: 80", fmt="yaml")

    with pytest.raises(ValueError, match="invalid YAML mapping line"):
        chunk_config_paths("not_a_mapping_line", fmt="yaml")

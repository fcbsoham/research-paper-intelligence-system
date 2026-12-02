import json
import logging

import pytest

from rpis.config import ConfigError, Settings
from rpis.logging_setup import configure_logging, get_logger


def test_defaults_are_valid():
    Settings().validate()


def test_from_env_overrides(monkeypatch, tmp_path):
    monkeypatch.setenv("RPIS_CHUNK_SIZE", "500")
    monkeypatch.setenv("RPIS_CHUNK_OVERLAP", "50")
    monkeypatch.setenv("RPIS_TOP_K", "3")
    monkeypatch.setenv("HF_TOKEN", "secret-token")
    s = Settings.from_env(env_file=tmp_path / "missing.env")
    assert (s.chunk_size, s.chunk_overlap, s.top_k) == (500, 50, 3)
    assert s.has_hf_token and "secret-token" not in repr(s)


def test_missing_token_is_not_fatal(monkeypatch, tmp_path):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    assert not Settings.from_env(env_file=tmp_path / "missing.env").has_hf_token


@pytest.mark.parametrize(
    "kwargs",
    [
        {"chunk_size": 50},
        {"chunk_overlap": 1000},
        {"top_k": 0},
        {"min_score": 2.0},
        {"llm_provider": "nope"},
    ],
)
def test_invalid_values_rejected(kwargs):
    with pytest.raises(ConfigError):
        Settings(**kwargs).validate()


def test_non_numeric_env_raises(monkeypatch, tmp_path):
    monkeypatch.setenv("RPIS_TOP_K", "abc")
    with pytest.raises(ConfigError):
        Settings.from_env(env_file=tmp_path / "missing.env")


def test_json_logging_with_extra(tmp_path):
    log_file = tmp_path / "app.log"
    configure_logging("INFO", log_file)
    get_logger("test").info("indexed", extra={"doc_id": "abc", "pages": 3})
    for h in logging.getLogger("rpis").handlers:
        h.flush()
    record = json.loads(log_file.read_text().splitlines()[-1])
    assert record["message"] == "indexed" and record["doc_id"] == "abc" and record["pages"] == 3

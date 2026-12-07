from pathlib import Path

import pytest

from deal_desk.ingest import load_contract_text


def test_loads_txt_file(tmp_path: Path):
    f = tmp_path / "contract.txt"
    f.write_text("Hello, contract.")
    assert load_contract_text(f) == "Hello, contract."


def test_rejects_unsupported_extension(tmp_path: Path):
    f = tmp_path / "contract.docx"
    f.write_text("irrelevant")
    with pytest.raises(ValueError, match="unsupported"):
        load_contract_text(f)


def test_handles_invalid_utf8_gracefully(tmp_path: Path):
    """Edge case: a mis-encoded upload must not crash ingestion."""
    f = tmp_path / "contract.txt"
    f.write_bytes(b"valid text \xff\xfe more text")
    text = load_contract_text(f)
    assert "valid text" in text

#!/usr/bin/env python3
"""Unit & mocked-API tests for scripts/09_zenodo_github_sync.py.

Verifies:
  1. Environment variable detection (`ZENODO_TOKEN`, `ZENODO_SANDBOX_TOKEN`, `ZENODO_AUTO_PUBLISH`)
     and safe rejection of non-ASCII / placeholder tokens.
  2. ORCID ISO 7064 Mod 11-2 validation and dummy-range filtering.
  3. Zenodo REST API client draft creation, bucket upload + MD5 verification, metadata +
     `prereserve_doi` reservation, and strict safe-publish guard (no irreversible publish unless
     `ZENODO_AUTO_PUBLISH=1`).
"""

from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path
from typing import Any, Dict, List
from unittest.mock import MagicMock, patch

import pytest

ROOT = Path("/mnt/e/rse_hydro_flood_mapping")
SYNC_SCRIPT = ROOT / "scripts" / "09_zenodo_github_sync.py"

spec = importlib.util.spec_from_file_location("zenodo_sync", SYNC_SCRIPT)
assert spec and spec.loader
zenodo_sync = importlib.util.module_from_spec(spec)
spec.loader.exec_module(zenodo_sync)


def test_placeholder_token_detection_and_env_routing(monkeypatch: pytest.MonkeyPatch) -> None:
    # 1. Placeholder non-ASCII token falls back to offline dry-run
    monkeypatch.setenv("ZENODO_TOKEN", "你的_Zenodo_Personal_Access_Token")
    monkeypatch.delenv("ZENODO_SANDBOX_TOKEN", raising=False)
    monkeypatch.delenv("ZENODO_AUTO_PUBLISH", raising=False)
    creds = zenodo_sync.detect_zenodo_credentials()
    assert creds["mode"] == "offline_dry_run"
    assert "non_ascii_placeholder" in creds["token_status"]
    assert creds["auto_publish"] is False

    # 2. Valid sandbox token routes to sandbox endpoint
    monkeypatch.delenv("ZENODO_TOKEN", raising=False)
    monkeypatch.setenv("ZENODO_SANDBOX_TOKEN", "AbCdEfGhIjKlMnOpQrStUvWxYz0123456789")
    creds_sb = zenodo_sync.detect_zenodo_credentials()
    assert creds_sb["mode"] == "online"
    assert creds_sb["target"] == "sandbox"
    assert creds_sb["api_base"] == zenodo_sync.ZENODO_SANDBOX_API
    assert creds_sb["auto_publish"] is False

    # 3. Production token takes precedence unless --sandbox; auto_publish requires ZENODO_AUTO_PUBLISH=1
    monkeypatch.setenv("ZENODO_TOKEN", "ZyXwVuTsRqPoNmLkJiHgFeDcBa9876543210")
    monkeypatch.setenv("ZENODO_AUTO_PUBLISH", "1")
    creds_prod = zenodo_sync.detect_zenodo_credentials()
    assert creds_prod["mode"] == "online"
    assert creds_prod["target"] == "production"
    assert creds_prod["api_base"] == zenodo_sync.ZENODO_PROD_API
    assert creds_prod["auto_publish"] is True


def test_orcid_validation_rejects_dummy_and_bad_checksum() -> None:
    assert zenodo_sync.is_valid_orcid("0000-0002-1825-0097") is True
    assert zenodo_sync.is_valid_orcid("0000-0000-0000-0001") is False
    assert zenodo_sync.is_valid_orcid("0000-0000-0000-0002") is False
    assert zenodo_sync.is_valid_orcid("0000-0002-1825-0098") is False


def test_zenodo_api_client_draft_prereserve_and_publish_guard(tmp_path: Path) -> None:
    f1 = tmp_path / "release_package_code_and_ledgers.zip"
    f2 = tmp_path / "Source_Data.xlsx"
    f1.write_bytes(b"PK\x03\x04mock-zip-content")
    f2.write_bytes(b"mock-xlsx-content")

    payloads = [
        {
            "filename": f1.name,
            "path": str(f1),
            "size_bytes": f1.stat().st_size,
            "md5": hashlib.md5(f1.read_bytes()).hexdigest(),
        },
        {
            "filename": f2.name,
            "path": str(f2),
            "size_bytes": f2.stat().st_size,
            "md5": hashlib.md5(f2.read_bytes()).hexdigest(),
        },
    ]
    api_meta = {
        "title": "Test HydroFloodNet Archive",
        "upload_type": "software",
        "prereserve_doi": True,
    }

    calls: List[str] = []

    def _make_resp(status_code: int, payload: Dict[str, Any]) -> MagicMock:
        m = MagicMock()
        m.status_code = status_code
        m.json.return_value = payload
        m.text = str(payload)
        return m

    mock_session = MagicMock()

    def fake_post(url: str, **kwargs: Any) -> MagicMock:
        calls.append(f"POST {url}")
        if url.endswith("/actions/publish"):
            return _make_resp(
                202,
                {
                    "doi": "10.5281/zenodo.9999999",
                    "links": {"record_html": "https://zenodo.org/records/9999999"},
                },
            )
        return _make_resp(
            201,
            {
                "id": 9999999,
                "links": {
                    "self": f"{zenodo_sync.ZENODO_PROD_API}/9999999",
                    "bucket": "https://zenodo.org/api/files/mock-bucket",
                    "publish": f"{zenodo_sync.ZENODO_PROD_API}/9999999/actions/publish",
                    "html": "https://zenodo.org/deposit/9999999",
                },
            },
        )

    def fake_put(url: str, **kwargs: Any) -> MagicMock:
        calls.append(f"PUT {url}")
        if "mock-bucket/" in url:
            fname = url.rsplit("/", 1)[-1]
            expected_md5 = payloads[0]["md5"] if fname == f1.name else payloads[1]["md5"]
            return _make_resp(200, {"checksum": f"md5:{expected_md5}"})
        assert kwargs["json"]["metadata"]["prereserve_doi"] is True
        return _make_resp(
            200,
            {
                "id": 9999999,
                "metadata": {"prereserve_doi": {"doi": "10.5281/zenodo.9999999"}},
                "links": {
                    "html": "https://zenodo.org/deposit/9999999",
                    "publish": f"{zenodo_sync.ZENODO_PROD_API}/9999999/actions/publish",
                },
            },
        )

    mock_session.post.side_effect = fake_post
    mock_session.put.side_effect = fake_put

    # 1. Draft mode (auto_publish=False): MUST reserve DOI and MUST NOT publish
    with patch.object(zenodo_sync.requests, "Session", return_value=mock_session):
        res_draft = zenodo_sync.upload_to_zenodo_api(
            api_base=zenodo_sync.ZENODO_PROD_API,
            token="ValidMockToken1234567890",
            api_meta=api_meta,
            payloads=payloads,
            auto_publish=False,
        )
    assert res_draft["state"] == "draft_prereserved"
    assert res_draft["prereserve_doi"] == "10.5281/zenodo.9999999"
    assert res_draft["published_doi"] is None
    assert not any("/actions/publish" in c for c in calls), "Must NOT publish unless ZENODO_AUTO_PUBLISH=1"
    assert len(res_draft["uploaded_files"]) == 2
    assert all(u["md5_verified"] for u in res_draft["uploaded_files"])

    # 2. Explicit auto_publish=True: calls /actions/publish
    calls.clear()
    with patch.object(zenodo_sync.requests, "Session", return_value=mock_session):
        res_pub = zenodo_sync.upload_to_zenodo_api(
            api_base=zenodo_sync.ZENODO_PROD_API,
            token="ValidMockToken1234567890",
            api_meta=api_meta,
            payloads=payloads,
            auto_publish=True,
        )
    assert res_pub["state"] == "published"
    assert res_pub["published_doi"] == "10.5281/zenodo.9999999"
    assert any("/actions/publish" in c for c in calls)

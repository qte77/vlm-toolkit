"""Tests for vlm_toolkit.setup_models — registry-driven weight downloads.

The URL opener is replaced by a fake; no network or model file is touched.
"""

from __future__ import annotations

import io
import urllib.error
import urllib.request
from email.message import Message
from pathlib import Path

import pytest

from vlm_toolkit import setup_models


class _Response(io.BytesIO):
    def __init__(self, body: bytes, url: str, length: int | None = None) -> None:
        super().__init__(body)
        self._url = url
        self.headers = {"Content-Length": str(len(body) if length is None else length)}

    def geturl(self) -> str:
        return self._url


@pytest.fixture
def fetched(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Serve `b"weights"` for every URL; return the list of URLs requested."""
    calls: list[str] = []

    def _open(url: str, timeout: float) -> _Response:
        assert timeout > 0
        calls.append(url)
        return _Response(b"weights", url)

    monkeypatch.setattr(setup_models._OPENER, "open", _open)
    return calls


def _serve(monkeypatch: pytest.MonkeyPatch, response: _Response) -> None:
    monkeypatch.setattr(setup_models._OPENER, "open", lambda _url, timeout: response)


def test_downloads_model_and_mmproj_of_one_entry(tmp_path: Path, fetched: list[str]) -> None:
    assert setup_models.main(["moondream", "--cache-dir", str(tmp_path)]) == 0
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "moondream2-mmproj-f16.gguf",
        "moondream2-text-model-f16.gguf",
    ]
    assert len(fetched) == 2


def test_no_keys_downloads_every_registry_url(tmp_path: Path, fetched: list[str]) -> None:
    assert setup_models.main(["--cache-dir", str(tmp_path)]) == 0
    assert (tmp_path / "yolo26n.pt").read_bytes() == b"weights"
    # 3 VLM entries x (model, mmproj) + 2 detector weights, no filename collisions.
    assert len(fetched) == len(list(tmp_path.iterdir())) == 8


def test_present_file_is_not_downloaded_again(tmp_path: Path, fetched: list[str]) -> None:
    (tmp_path / "yolo26n.pt").write_bytes(b"old")
    assert setup_models.main(["yolo26n", "--cache-dir", str(tmp_path)]) == 0
    assert fetched == []
    assert (tmp_path / "yolo26n.pt").read_bytes() == b"old"


def test_unknown_key_downloads_nothing(
    tmp_path: Path, fetched: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    assert setup_models.main(["yolo26n", "nope", "--cache-dir", str(tmp_path)]) == 1
    assert fetched == []
    assert "nope" in capsys.readouterr().err


def test_truncated_download_leaves_no_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    url = "https://example.invalid/m.gguf"
    _serve(monkeypatch, _Response(b"half", url, length=8))
    with pytest.raises(OSError, match="incomplete"):
        setup_models.download(url, tmp_path / "m.gguf")
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    ("url", "final_url"),
    [
        ("http://example.invalid/m.gguf", "http://example.invalid/m.gguf"),
        ("https://example.invalid/m.gguf", "http://example.invalid/m.gguf"),
    ],
)
def test_non_https_url_or_redirect_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, url: str, final_url: str
) -> None:
    _serve(monkeypatch, _Response(b"x", final_url))
    with pytest.raises(ValueError, match="https"):
        setup_models.download(url, tmp_path / "m.gguf")
    assert list(tmp_path.iterdir()) == []


def test_non_https_url_is_refused_before_any_request(tmp_path: Path, fetched: list[str]) -> None:
    with pytest.raises(ValueError, match="https"):
        setup_models.download("http://example.invalid/m.gguf", tmp_path / "m.gguf")
    assert fetched == []


def test_redirect_hop_to_http_is_refused() -> None:
    handler = next(
        h
        for h in setup_models._OPENER.handlers
        if isinstance(h, urllib.request.HTTPRedirectHandler)
    )
    request = urllib.request.Request("https://example.invalid/m.gguf")
    with pytest.raises(ValueError, match="https"):
        handler.redirect_request(
            request, io.BytesIO(), 302, "Found", Message(), "http://example.invalid/m.gguf"
        )


def test_response_without_content_length_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    url = "https://example.invalid/m.gguf"
    response = _Response(b"x", url)
    del response.headers["Content-Length"]
    _serve(monkeypatch, response)
    with pytest.raises(OSError, match="Content-Length"):
        setup_models.download(url, tmp_path / "m.gguf")
    assert list(tmp_path.iterdir()) == []


def test_http_error_is_reported_with_url(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def _open(url: str, timeout: float) -> _Response:
        raise urllib.error.HTTPError(url, 404, "Not Found", Message(), None)

    monkeypatch.setattr(setup_models._OPENER, "open", _open)
    assert setup_models.main(["yolo26n", "--cache-dir", str(tmp_path)]) == 1
    err = capsys.readouterr().err
    assert "404" in err
    assert "yolo26n.pt" in err

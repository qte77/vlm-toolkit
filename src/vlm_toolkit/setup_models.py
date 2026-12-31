"""Download the weights listed in the `models.toml` registry.

    python -m vlm_toolkit.setup_models [KEY ...] [--cache-dir DIR]

Without keys every entry is fetched. Filenames are the URL basenames; files
already present are kept.
"""

from __future__ import annotations

import argparse
import shutil
import sys
import tomllib
import urllib.request
from http.client import HTTPMessage
from importlib.resources import files
from pathlib import Path
from typing import IO

DEFAULT_CACHE_DIR = Path.home() / ".cache" / "vlm-toolkit" / "models"
_URL_KEYS = ("model_url", "mmproj_url", "weights_url")
_TIMEOUT_S = 60.0  # per socket operation, not for the whole download


def _require_https(url: str) -> None:
    if not url.startswith("https://"):
        msg = f"refusing non-https URL: {url}"
        raise ValueError(msg)


class _HttpsOnlyRedirect(urllib.request.HTTPRedirectHandler):
    """Refuse any redirect hop that leaves HTTPS, before it is requested."""

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: IO[bytes],
        code: int,
        msg: str,
        headers: HTTPMessage,
        newurl: str,
    ) -> urllib.request.Request | None:
        _require_https(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


_OPENER = urllib.request.build_opener(_HttpsOnlyRedirect)


def download(url: str, dest: Path) -> bool:
    """Fetch `url` into `dest`. False if `dest` already exists.

    Writes to `<dest>.part` and renames on success, so an interrupted run is
    never mistaken for a complete file.
    """
    if dest.exists():
        return False
    _require_https(url)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    try:
        with _OPENER.open(url, timeout=_TIMEOUT_S) as response:  # noqa: S310  # nosec B310
            _require_https(response.geturl())
            expected = response.headers.get("Content-Length")
            if expected is None:
                msg = f"no Content-Length, cannot verify the download: {url}"
                raise OSError(msg)
            with part.open("wb") as out:
                shutil.copyfileobj(response, out)
        if part.stat().st_size != int(expected):
            msg = f"incomplete download: {url}"
            raise OSError(msg)
        part.replace(dest)
    finally:
        part.unlink(missing_ok=True)
    return True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m vlm_toolkit.setup_models")
    parser.add_argument("keys", nargs="*", help="models.toml entries (default: all)")
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    args = parser.parse_args(argv)

    registry = tomllib.loads(
        files("vlm_toolkit").joinpath("models.toml").read_text(encoding="utf-8")
    )
    keys: list[str] = args.keys or list(registry)
    unknown = [key for key in keys if key not in registry]
    if unknown:
        print(
            f"Unknown model(s): {', '.join(unknown)}. Available: {', '.join(registry)}",
            file=sys.stderr,
        )
        return 1

    cache_dir: Path = args.cache_dir.expanduser()
    for key in keys:
        for url_key in _URL_KEYS:
            url: str | None = registry[key].get(url_key)
            if url is None:
                continue
            dest = cache_dir / url.rsplit("/", 1)[-1]
            try:
                state = "downloaded" if download(url, dest) else "already present"
            except (OSError, ValueError) as exc:  # URLError and timeouts are OSError
                print(f"{key}: download of {url} failed: {exc}", file=sys.stderr)
                return 1
            print(f"{key}: {dest} ({state})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

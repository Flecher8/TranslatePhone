"""Download pinned model weights and the portable Windows CUDA runtime."""

import argparse
import hashlib
import shutil
import subprocess
import time
import tomllib
import urllib.request
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = Path(__file__).with_name("model_assets.toml")


@dataclass(frozen=True)
class Asset:
    url: str
    path: Path
    digest: str
    range_size: int | None


def read_catalog() -> tuple[list[str], dict[str, list[Asset]]]:
    with MANIFEST.open("rb") as source:
        manifest = tomllib.load(source)
    groups: dict[str, list[Asset]] = {}
    for bundle in manifest["source"]:
        assets = groups.setdefault(bundle["group"], [])
        for entry in bundle["files"]:
            path = ROOT / entry["path"]
            url = bundle["url"] + entry.get("remote", path.name)
            assets.append(Asset(url, path, entry["digest"], entry.get("range_size")))
    return manifest["default"], groups


def download_ranges(url: str, partial: Path, size: int) -> None:
    """Fetch bounded ranges; preserve a contiguous verified-length prefix on retries."""
    start = partial.stat().st_size if partial.exists() else 0
    if start > size:
        partial.unlink()
        start = 0
    chunk = 16 * 1024 * 1024

    def fetch(offset: int) -> Path:
        end = min(offset + chunk, size) - 1
        target = partial.with_name(f"{partial.name}.{offset}")
        for attempt in range(3):
            try:
                request = urllib.request.Request(
                    f"{url}?download=true&offset={offset}", headers={"Range": f"bytes={offset}-{end}"},
                )
                with urllib.request.urlopen(request, timeout=120) as response:
                    if response.headers.get("Content-Range") != f"bytes {offset}-{end}/{size}":
                        raise OSError("Server did not confirm the requested range")
                    with target.open("wb") as dest:
                        shutil.copyfileobj(response, dest, length=1024 * 1024)
                if target.stat().st_size != end - offset + 1:
                    raise OSError("Incomplete response")
                return target
            except (OSError, TimeoutError):
                if attempt == 2:
                    raise
                time.sleep(2 ** attempt)

    with ThreadPoolExecutor(max_workers=4) as pool, partial.open("ab") as dest:
        for result in pool.map(fetch, range(start, size, chunk)):
            with result.open("rb") as source:
                shutil.copyfileobj(source, dest, length=1024 * 1024)
            dest.flush()
            result.unlink()


def matches(path: Path, expected: str) -> bool:
    if not path.is_file():
        return False
    with path.open("rb") as source:
        if len(expected) == 40:
            # Small Hugging Face files are ordinary Git blobs.
            digest = hashlib.sha1(f"blob {path.stat().st_size}\0".encode() + source.read())
        else:
            digest = hashlib.file_digest(source, "sha256")
    return digest.hexdigest() == expected


def download(asset: Asset) -> Path:
    target = asset.path
    if matches(target, asset.digest):
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    print(f"Downloading {target.name}", flush=True)
    if asset.range_size:
        download_ranges(asset.url, partial, asset.range_size)
    else:
        subprocess.run(
            ["curl.exe", "--fail", "--location", "--silent", "--show-error", "--retry", "3",
             "--connect-timeout", "15", "--continue-at", "-", "--output", str(partial), asset.url],
            check=True,
        )
    if not matches(partial, asset.digest):
        partial.unlink()
        raise ValueError(f"Checksum mismatch: {target.name}. Please run preparation again.")
    partial.replace(target)
    print(f"Verified {target.name}", flush=True)
    return target


def main() -> None:
    defaults, groups = read_catalog()
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument(
        "--model", nargs="+", choices=[*groups, "all"],
        help="Install and verify the named groups, or all models and the runtime.",
    )
    selection.add_argument(
        "--qwen35", choices=["4b", "9b", "all"],
        help="Install only the selected optional Qwen3.5 weights and model cards.",
    )
    args = parser.parse_args()
    selected = args.model or defaults
    if args.qwen35:
        sizes = ["4b", "9b"] if args.qwen35 == "all" else [args.qwen35]
        selected = ["qwen3.5-" + size for size in sizes]
    if "all" in selected:
        selected = list(groups)
    selected = list(dict.fromkeys(selected))
    assets = [asset for group in selected for asset in groups[group]]
    with ThreadPoolExecutor(max_workers=4) as pool:
        paths = list(pool.map(download, assets))
    if "runtime" in selected:
        extract_runtime(paths)
    print("Verified groups: " + ", ".join(selected), flush=True)


def extract_runtime(paths: list[Path]) -> None:
    runtime = ROOT / "runtime" / "llama"
    runtime.mkdir(parents=True, exist_ok=True)
    for path in paths:
        if path.suffix != ".zip":
            continue
        with zipfile.ZipFile(path) as bundle:
            for member in bundle.infolist():
                name = Path(member.filename).name
                if name == "llama-server.exe" or name.endswith(".dll") or name.startswith("LICENSE"):
                    target = runtime / name
                    if target.is_file() and target.stat().st_size == member.file_size:
                        with target.open("rb") as current:
                            checksum = 0
                            for block in iter(lambda: current.read(1024 * 1024), b""):
                                checksum = zlib.crc32(block, checksum)
                        if checksum == member.CRC:
                            continue
                    pending = target.with_name(target.name + ".new")
                    with bundle.open(member) as source, pending.open("wb") as dest:
                        shutil.copyfileobj(source, dest)
                    pending.replace(target)
    if not (runtime / "llama-server.exe").is_file():
        raise FileNotFoundError("llama-server.exe missing in verified runtime bundle")


if __name__ == "__main__":
    main()

"""Download an HF model once to a persistent cache, verify every shard, copy it to local disk, return the local path."""
from __future__ import annotations

import glob
import json
import logging
import os
import shutil
import time

logger = logging.getLogger(__name__)

__all__ = ["model_is_complete", "ensure_local_model"]


def model_is_complete(model_dir: str) -> bool:
    """Return True iff ``model_dir`` holds every weight shard the model needs."""
    if not os.path.exists(os.path.join(model_dir, "config.json")):
        return False
    index = os.path.join(model_dir, "model.safetensors.index.json")
    if os.path.exists(index):
        with open(index) as fh:
            shards = set(json.load(fh)["weight_map"].values())
        return all(os.path.exists(os.path.join(model_dir, s)) for s in shards)
    return bool(glob.glob(os.path.join(model_dir, "*.safetensors")))


def ensure_local_model(
    repo: str,
    drive_dir: str | None = None,
    local_dir: str | None = None,
    *,
    token: str | None = None,
    allow_patterns: list[str] | None = None,
    max_workers: int = 1,
    max_attempts: int = 6,
    hf_transfer: bool = False,
    verbose: bool = True,
) -> str:
    """Materialize an HF model on local disk; return the local path to load from.

    Args:
        drive_dir: persistent cache (e.g. Google Drive); None downloads straight to local_dir.
        local_dir: local-disk dir to load from (default ``/content/<repo-name>``).
        hf_transfer: use the Rust downloader (default False: it hides 429s as hangs).
    """
    from huggingface_hub import snapshot_download

    def _say(msg: str) -> None:
        logger.info(msg)
        if verbose:
            print(f"[model_cache] {msg}")

    # hf_transfer hides 429s as hangs; set explicitly (a cell may have set "1").
    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1" if hf_transfer else "0"
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "30")

    name = repo.rstrip("/").split("/")[-1]
    local_dir = local_dir or f"/content/{name}"

    def _fill(target: str) -> None:
        for attempt in range(1, max_attempts + 1):
            if model_is_complete(target):
                return
            _say(f"downloading {repo} → {target} (attempt {attempt}/{max_attempts}) …")
            snapshot_download(
                repo,
                local_dir=target,
                token=token,
                allow_patterns=allow_patterns,
                max_workers=max_workers,
            )
        if not model_is_complete(target):
            raise RuntimeError(
                f"[model_cache] {repo} still incomplete in {target} after {max_attempts} "
                "attempts — likely still rate-limited. Get a fresh Colab runtime (new IP) "
                "and/or pass token=..., then retry."
            )

    source = drive_dir or local_dir
    _fill(source)

    if source != local_dir:
        if model_is_complete(local_dir):
            _say(f"local copy already present: {local_dir}")
        else:
            # Skip download metadata, partials and locks; retry transient FUSE errors.
            _ignore = shutil.ignore_patterns(
                ".cache", ".locks", "*.lock", "*.incomplete", "*.metadata")
            for attempt in range(1, 4):
                if os.path.isdir(local_dir):
                    shutil.rmtree(local_dir)  # remove a partial copy
                t = time.time()
                _say(f"copying {source} → {local_dir} "
                     f"(local load; Drive's mmap hangs) …")
                try:
                    shutil.copytree(source, local_dir, ignore=_ignore)
                    break
                except (shutil.Error, OSError) as exc:
                    _say(f"copy attempt {attempt}/3 failed: {exc}")
                    if attempt == 3:
                        raise RuntimeError(
                            "[model_cache] copying the Drive cache to local disk "
                            "kept failing. If the error says 'Transport endpoint "
                            "is not connected', the Drive FUSE mount has died: "
                            "Runtime → Restart session, remount Drive, and re-run "
                            "(the Drive cache itself is fine — no re-download)."
                        ) from exc
                    time.sleep(10)
            if not model_is_complete(local_dir):
                raise RuntimeError(
                    f"[model_cache] local copy at {local_dir} is incomplete after "
                    "the copy — delete the dir and re-run this cell."
                )
            _say(f"copied in {time.time() - t:.0f}s")

    _say(f"ready — load with FastModel.from_pretrained(model_name='{local_dir}', ...)")
    return local_dir

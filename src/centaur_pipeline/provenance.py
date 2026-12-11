"""Run provenance, content fingerprints, and immutable configuration safety."""
from __future__ import annotations
import hashlib, json, os, platform, subprocess, sys
from pathlib import Path
from typing import Any

def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)

def fingerprint(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()

def file_sha256(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()

def git_sha(cwd: str | Path | None = None) -> str | None:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=cwd, text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return None

def runtime_metadata() -> dict[str, Any]:
    data: dict[str, Any] = {"python": sys.version, "platform": platform.platform(), "machine": platform.machine(),
        "hostname": platform.node(), "cuda_available": False, "gpu_name": None, "gpu_memory_bytes": None}
    for package in ("torch", "transformers", "tokenizers", "numpy", "pandas", "scipy", "scikit-learn"):
        try:
            from importlib.metadata import version
            data[package] = version(package)
        except Exception:
            data[package] = None
    try:
        import torch
        data["cuda_available"] = bool(torch.cuda.is_available())
        if data["cuda_available"]:
            p = torch.cuda.get_device_properties(0)
            data["gpu_name"], data["gpu_memory_bytes"] = p.name, int(p.total_memory)
    except Exception:
        pass
    return data

def make_run_manifest(config: dict[str, Any], inputs: dict[str, str], run_id: str | None = None) -> dict[str, Any]:
    base = {"schema_version": 1, "config": config, "config_fingerprint": fingerprint(config),
        "input_fingerprints": inputs, "git_commit": git_sha(), "runtime": runtime_metadata(),
        "run_id": run_id, "synthetic_mode": bool(config.get("synthetic_mode", False))}
    base["manifest_fingerprint"] = fingerprint({k: v for k, v in base.items() if k not in {"runtime", "run_id"}})
    return base

def write_or_validate_manifest(path: str | Path, manifest: dict[str, Any]) -> None:
    """Create a run manifest once; refuse to mix changed configs/inputs into its outputs."""
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        old = json.loads(path.read_text(encoding="utf-8"))
        for key in ("config_fingerprint", "input_fingerprints", "manifest_fingerprint"):
            if old.get(key) != manifest.get(key):
                raise ValueError(f"Run manifest mismatch at {key}; use a new run/output directory. Existing outputs were not changed.")
        return
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)

def write_or_validate_run_lock(path: str | Path, config: dict[str, Any], inputs: dict[str, str]) -> dict[str, Any]:
    """Lock a multi-stage output directory to exact config, inputs, and code.

    If outputs already exist without this lock, fail closed instead of attaching a
    new manifest to artifacts whose provenance is unknown.
    """
    path = Path(path)
    manifest = {"schema_version": 1, "config": config, "config_fingerprint": fingerprint(config),
        "input_fingerprints": inputs}
    manifest["manifest_fingerprint"] = fingerprint(manifest)
    if path.exists():
        old = json.loads(path.read_text(encoding="utf-8"))
        if old != manifest:
            raise ValueError("Run directory manifest mismatch against requested config/inputs; use a fresh output directory to preserve existing files")
        return old
    if path.parent.exists() and any(path.parent.iterdir()):
        raise ValueError(f"Run directory already contains outputs but has no manifest: {path.parent}; use a fresh output directory")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return manifest

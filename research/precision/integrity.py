"""Bind a complete precision cohort to its frozen inputs, without relying on Git.

The sidecar detects accidental changes and mixing runs. It is a consistency
check against the published manifest, not a signature or proof of execution.
"""
from hashlib import sha256
import json
from pathlib import Path


def policy_id(layout_key, policy):
    """Digest the complete, layout-specific frozen policy in canonical JSON."""
    payload = json.dumps([layout_key, policy], sort_keys=True, separators=(",", ":"),
                         allow_nan=False)
    return sha256(payload.encode("utf-8")).hexdigest()


def _manifest(out, cohort, raw):
    data = {
        "schema": "precision-cohort-v1",
        "cohort": cohort,
        "file": f"test_{cohort}.csv.gz",
        "bytes": len(raw),
        "sha256": sha256(raw).hexdigest(),
        "freeze_sha256": sha256((out / "freeze.json").read_bytes()).hexdigest(),
    }
    return (json.dumps(data, indent=2, sort_keys=True) + "\n").encode("utf-8")


def record_cohort(out, cohort):
    """Write once generation has closed the gzip stream."""
    out = Path(out)
    raw = (out / f"test_{cohort}.csv.gz").read_bytes()
    (out / f"test_{cohort}.manifest.json").write_bytes(_manifest(out, cohort, raw))


def verified_raw(out, cohort):
    """Check and return the same bytes so parsing never reopens the raw file."""
    out = Path(out)
    raw = (out / f"test_{cohort}.csv.gz").read_bytes()
    manifest = (out / f"test_{cohort}.manifest.json").read_bytes()
    if manifest != _manifest(out, cohort, raw):
        raise ValueError(f"cohort {cohort} manifest mismatch for raw data or freeze.json")
    return raw

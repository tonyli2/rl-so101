"""Verify an extracted experiment bundle and relocate runtime paths explicitly."""

import hashlib
import json
from pathlib import Path

root = Path(__file__).resolve().parents[2]
bundle = json.loads((root / "cloud-bundle.json").read_text())
report_path = root / "cloud-relocation.json"
prior = json.loads(report_path.read_text()) if report_path.exists() else None
manifest_name = bundle["bundle"] + "/manifest.json"
for name, expected in bundle["files"].items():
    path = root / name
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if prior and name == manifest_name:
        expected = prior["relocated_manifest_sha256"]
    if actual != expected:
        raise ValueError("Bundle checksum mismatch: " + name)
manifest_path = root / manifest_name
manifest = json.loads(manifest_path.read_text())
manifest["checkpoint"] = str(root / bundle["checkpoint"])
manifest["reference"] = str(root / bundle["reference"])
manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
report = dict(
    original_root=bundle["original_root"],
    workspace_root=str(root),
    original_manifest_sha256=bundle["files"][manifest_name],
    relocated_manifest_sha256=hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
    verified_files=len(bundle["files"]),
    unchanged="compiled models, bootstrap arrays, checkpoint weights, normalizers and validation cases",
    sb3_pythonpath=str(root / "vendor/sb3"),
)
report_path.write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report, indent=2))

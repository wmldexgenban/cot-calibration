"""Download the immutable assets needed for GPU experiments."""

import argparse
import hashlib
import json
from pathlib import Path

from huggingface_hub import hf_hub_download, HfApi

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "outputs/rebuttal_2026_10/assets"


def save(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def verify(path, file):
    if path.stat().st_size != file["bytes"]:
        raise ValueError(f"Unexpected size for {path.name}")
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != file["sha256"]:
        raise ValueError(f"SHA-256 mismatch for {path.name}")


def fetch(spec):
    repo = spec["id"]
    revision = spec["revision"]
    local_dir = ASSETS / spec["dir"]
    local_dir.mkdir(parents=True, exist_ok=True)
    dataset = spec["dir"] == "gsm8k"
    api = HfApi()
    entries = []
    for file in spec["files"]:
        path = local_dir / file["name"]
        if not path.is_file():
            path = Path(hf_hub_download(repo, file["name"], revision=revision,
                                        repo_type="dataset" if dataset else "model", local_dir=local_dir))
        verify(path, file)
        entries.append({"file": path.name, "path": str(path.resolve()), "bytes": file["bytes"],
                        "sha256": file["sha256"], "lfs_sha256": file.get("lfs_sha256")})
    if spec["dir"] == "pythia-1.4b":
        info = api.model_info(repo, revision=revision, files_metadata=True)
        if info.sha != revision or info.id != repo:
            raise ValueError("Hugging Face did not return the pinned Pythia model identity")
        siblings = [{"rfilename": item.rfilename, "size": item.size, "blobId": item.blob_id,
                     **({"lfs": {"size": item.lfs.size, "sha256": item.lfs.sha256}}
                        if item.lfs else {})} for item in info.siblings]
        by_name = {item["rfilename"]: item for item in siblings}
        for item in entries:
            item["lfs_sha256"] = by_name[item["file"]].get("lfs", {}).get("sha256")
        save(local_dir / "repository_metadata.json", {"modelId": repo, "id": repo, "sha": revision,
                                                      "siblings": siblings})
    elif not dataset:
        save(local_dir / "asset_manifest.json", {"model": repo, "revision": revision,
                                                 "status": "complete", "files": entries})
    print(f"Verified {repo}@{revision} ({len(entries)} files)")
    return entries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope", choices=("pythia", "natural", "all"), default="all",
                        help="Pythia + GSM8K for Tables 2/4, add Qwen checkpoints for Table 9")
    args = parser.parse_args()
    pythia, gsm8k, *qwen = json.loads((Path(__file__).with_name("assets.json")).read_text(encoding="utf-8"))
    files = []
    if args.scope in ("pythia", "all"):
        files.extend(fetch(pythia))
    manifest = ASSETS / "manifest.json"
    if args.scope == "natural" and manifest.exists():
        prior = json.loads(manifest.read_text(encoding="utf-8"))
        model_dir = (ASSETS / pythia["dir"]).resolve()
        if prior.get("model_revision") == pythia["revision"]:
            files.extend(row for row in prior["files"] if Path(row["path"]).parent == model_dir)
    files.extend(fetch(gsm8k))
    save(manifest,
         {"model": pythia["id"], "model_revision": pythia["revision"],
          "dataset": gsm8k["id"], "dataset_revision": gsm8k["revision"],
          "status": "complete", "files": files})
    if args.scope in ("natural", "all"):
        for spec in qwen:
            fetch(spec)


if __name__ == "__main__":
    main()

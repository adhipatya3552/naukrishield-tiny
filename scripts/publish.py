"""Publish NaukriShield-Tiny: LoRA adapter + model card to Hugging Face, dataset to HF,
and prepare the Kaggle Models / Datasets upload folders.

Needs: HF_TOKEN (write) in the environment; for Kaggle, the kaggle CLI with ~/.kaggle/kaggle.json.
Nothing is uploaded unless you pass --go (dry run prints what would happen).

    python scripts/publish.py --hf-user YOUR_HF_NAME --kaggle-user YOUR_KAGGLE_NAME            # dry run
    python scripts/publish.py --hf-user YOUR_HF_NAME --kaggle-user YOUR_KAGGLE_NAME --go
    kaggle models create -p release/kaggle_model      # then: kaggle models instances create -p release/kaggle_model/instance
    kaggle datasets create -p release/kaggle_dataset
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL_NAME = "naukrishield-tiny"
DATASET_NAME = "naukrishield-job-offers"


def stage_kaggle(kaggle_user: str, base_model: str) -> None:
    rel = ROOT / "release"
    # --- model ---
    mdir = rel / "kaggle_model"
    inst = mdir / "instance"
    if inst.exists():
        shutil.rmtree(inst)
    shutil.copytree(ROOT / "model" / "adapter", inst)
    shutil.copy(ROOT / "MODEL_CARD.md", inst / "README.md")
    (mdir / "model-metadata.json").write_text(json.dumps({
        "ownerSlug": kaggle_user, "title": "NaukriShield-Tiny", "slug": MODEL_NAME, "isPrivate": False,
        "description": (ROOT / "MODEL_CARD.md").read_text(encoding="utf-8"),
    }, indent=2), encoding="utf-8")
    (inst / "model-instance-metadata.json").write_text(json.dumps({
        "ownerSlug": kaggle_user, "modelSlug": MODEL_NAME, "instanceSlug": "lora-v1", "framework": "transformers",
        "overview": f"LoRA adapter for {base_model}, trained with Adaption AutoScientist.",
        "usage": "See README.md", "licenseName": "Apache 2.0", "fineTunable": True,
        "trainingData": [f"{kaggle_user}/{DATASET_NAME}"], "baseModelInstanceId": None,
    }, indent=2), encoding="utf-8")
    # --- dataset ---
    ddir = rel / "kaggle_dataset"
    ddir.mkdir(parents=True, exist_ok=True)
    for src in [ROOT / "data/build/train_clean.jsonl", ROOT / "data/seed/offers.jsonl", ROOT / "data/test/heldout.jsonl",
                ROOT / "DATASET_CARD.md"]:
        if src.exists():
            shutil.copy(src, ddir / src.name)
    (ddir / "dataset-metadata.json").write_text(json.dumps({
        "title": "NaukriShield Job Offers (multilingual scam labels)", "id": f"{kaggle_user}/{DATASET_NAME}",
        "licenses": [{"name": "CC-BY-4.0"}],
    }, indent=2), encoding="utf-8")
    print("Kaggle folders ready in", rel)


def push_hf(hf_user: str, go: bool) -> None:
    from huggingface_hub import HfApi
    api = HfApi()
    model_repo, data_repo = f"{hf_user}/{MODEL_NAME}", f"{hf_user}/{DATASET_NAME}"
    plan = [
        ("model", model_repo, ROOT / "model" / "adapter", None),
        ("model", model_repo, ROOT / "MODEL_CARD.md", "README.md"),
        ("model", model_repo, ROOT / "results" / "RESULTS.md", "RESULTS.md"),
        ("dataset", data_repo, ROOT / "data" / "build" / "train_clean.jsonl", "train.jsonl"),
        ("dataset", data_repo, ROOT / "data" / "seed" / "offers.jsonl", "seed_offers.jsonl"),
        ("dataset", data_repo, ROOT / "data" / "test" / "heldout.jsonl", "test.jsonl"),
        ("dataset", data_repo, ROOT / "DATASET_CARD.md", "README.md"),
    ]
    for kind, repo, path, dest in plan:
        print(f"{'UPLOAD' if go else 'would upload'} {path.relative_to(ROOT)} -> {kind}:{repo}/{dest or ''}")
    if not go:
        return
    api.create_repo(model_repo, repo_type="model", exist_ok=True)
    api.create_repo(data_repo, repo_type="dataset", exist_ok=True)
    for kind, repo, path, dest in plan:
        if not path.exists():
            print("  skip (missing):", path)
            continue
        if path.is_dir():
            api.upload_folder(folder_path=str(path), repo_id=repo, repo_type=kind)
        else:
            api.upload_file(path_or_fileobj=str(path), path_in_repo=dest, repo_id=repo, repo_type=kind)
    print(f"done: https://huggingface.co/{model_repo}  https://huggingface.co/datasets/{data_repo}")


def main() -> None:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf-user", required=True)
    ap.add_argument("--kaggle-user", required=True)
    ap.add_argument("--base-model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--go", action="store_true")
    a = ap.parse_args()
    if not (ROOT / "model" / "adapter").exists():
        raise SystemExit("model/adapter missing: run `python scripts/adaption_pipeline.py fetch-model` first")
    push_hf(a.hf_user, a.go)
    stage_kaggle(a.kaggle_user, a.base_model)


if __name__ == "__main__":
    main()

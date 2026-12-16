"""End-to-end Adaption pipeline for NaukriShield-Tiny, one stage at a time.

Every stage that spends credits only ESTIMATES unless you pass --go.
State (dataset ids, run ids) is kept in runs/state.json so you can resume.

    set ADAPTION_API_KEY=pt_live_.......            (PowerShell: $env:ADAPTION_API_KEY="...")
    python scripts/adaption_pipeline.py models                 # list trainable models (free)
    python scripts/adaption_pipeline.py upload                 # 1. upload seed rows (free)
    python scripts/adaption_pipeline.py expand   [--go]        # 2. Expand: similar rows from seeds
    python scripts/adaption_pipeline.py adapt    [--go]        # 3. Blueprint + translate + dedupe
    python scripts/adaption_pipeline.py quality                # 3b. custom-rubric eval of the data
    python scripts/adaption_pipeline.py download               # 4. pull adapted rows locally
    python scripts/adaption_pipeline.py clean                  # 5. schema/leak filter (local, free)
    python scripts/adaption_pipeline.py upload-clean           # 6. upload cleaned train set (free)
    python scripts/adaption_pipeline.py train    [--go]        # 7. AutoScientist
    python scripts/adaption_pipeline.py status                 # show run progress
    python scripts/adaption_pipeline.py fetch-model            # 8. download best checkpoint
"""
from __future__ import annotations

import argparse
import json
import sys
import tarfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from naukrishield.schema import RED_FLAGS, SCAM_TYPES, VERDICTS, build_prompt, dominant_script, parse_output, validate  # noqa: E402

STATE = ROOT / "runs" / "state.json"
BUILD = ROOT / "data" / "build"

# ---- knobs (change here, not in the code below) -----------------------------
SIMILAR_ROWS = 3000                      # Expand: new offers in the style of the seeds
TRANSLATE = {"languages": ["hi", "bn", "ta", "te", "mr"], "sample_rate": 1.0}
BASE_MODEL = "Qwen/Qwen3.5-4B"      # Tiny AutoScientist (<10B). Alt: Qwen/Qwen3.5-2B, meta-llama/Llama-3.2-3B-Instruct
GENERAL_ROWS = 400                       # general rows mixed in to limit forgetting
MAX_ITERATIONS = 3
SCAM_RATIO = 1.2                         # at most 1.2 SCAM rows per non-SCAM row
SCAM_CAP_MIN = 900
BALANCE_SIMILAR_ROWS = 1500              # second Expand on genuine/verify seeds only
TARGET_WIN_RATE = 0.8

BLUEPRINT = f"""You write training data for NaukriShield, a job-offer scam checker for Indian job seekers.
The prompt holds the instructions and one job offer. The completion MUST be exactly one JSON object and nothing else:
{{"verdict": one of {list(VERDICTS)}, "scam_type": one of {list(SCAM_TYPES)}, "red_flags": [subset of {list(RED_FLAGS)}],
"explanation": "2-4 short sentences", "next_steps": ["2-4 short safe actions"]}}
Labelling rules:
- SCAM: the offer asks for any money (fee, deposit, kit, training, visa, recharge), OTP / UPI PIN / card / bank login / ID documents before a formal offer, or is a like/review task job that needs prepayment.
- VERIFY_FIRST: nothing harmful is asked yet, but something is missing or odd (chat-only contact, free email, look-alike domain, very high pay, no interview).
- LIKELY_GENUINE: official channel (company domain, careers portal, employment exchange, official app), real interview/test, and no money or sensitive data asked.
- If the completion already contains a verdict and red_flags, keep them unless they clearly break these rules.
- red_flags must only list signals that are actually present in the offer text. LIKELY_GENUINE uses scam_type "none" and usually no flags.
Style: write explanation and next_steps in the SAME language and script as the offer (Hinglish stays in Roman script).
Calm, respectful, Grade-8 reading level. Never claim 100% certainty. Never tell the user to pay or share OTP/bank details.
For SCAM, next_steps must include reporting at cybercrime.gov.in or calling 1930 if money was already paid."""

QUALITY_RUBRIC = """Score the completion from 0 to 10 for a job-offer scam checker:
+3 the completion is one valid JSON object with keys verdict, scam_type, red_flags, explanation, next_steps;
+3 the verdict follows the rules: SCAM if money/OTP/bank/ID data/prepaid tasks are asked, VERIFY_FIRST if only odd or missing details, LIKELY_GENUINE if official and nothing risky is asked;
+2 every red flag listed is actually present in the offer and no obvious flag is missed;
+1 explanation and next steps are in the same language and script as the offer;
+1 the advice is safe (never tells the user to pay or share OTP/bank data; mentions 1930/cybercrime.gov.in for scams).
Return only the number."""
# -----------------------------------------------------------------------------


def client():
    from dotenv import load_dotenv
    from adaption import Adaption
    load_dotenv(ROOT / ".env")  # ADAPTION_API_KEY lives in .env (git-ignored), never in code
    return Adaption()


def load_state() -> dict:
    return json.loads(STATE.read_text()) if STATE.exists() else {}


def save_state(**kw) -> dict:
    st = load_state()
    st.update(kw)
    STATE.parent.mkdir(parents=True, exist_ok=True)
    STATE.write_text(json.dumps(st, indent=2))
    return st


def wait_rows(c, dataset_id: str) -> int:
    while True:
        s = c.datasets.get_status(dataset_id)
        if s.status == "failed":
            raise RuntimeError(f"ingestion failed: {s.error_data}")
        if s.row_count is not None:
            return s.row_count
        time.sleep(5)


def credits_line(est) -> str:
    for k in ("estimated_credits_consumed", "estimated_credits"):
        if hasattr(est, k):
            return f"estimated credits: {getattr(est, k)}"
    return f"estimate: {est}"


# ---- stages -----------------------------------------------------------------
def cmd_models(a):
    for m in client().autoscientist.list_models().models:
        print(m.id, getattr(m, "api_model_size", ""), getattr(m, "methods", ""), getattr(m, "training_types", ""))


def cmd_upload(a):
    c = client()
    path = BUILD / "seed_sft.csv"
    if not path.exists():
        sys.exit("run scripts/build_dataset.py first")
    ds = c.datasets.upload_file(str(path), name="naukrishield-seed-v1",
                                column_mapping={"prompt": "prompt", "completion": "completion"})
    n = wait_rows(c, ds.dataset_id)
    save_state(seed_dataset=ds.dataset_id)
    print(f"seed dataset {ds.dataset_id}: {n} rows")


def cmd_expand(a):
    c, st = client(), load_state()
    ds = st["seed_dataset"]
    if not a.go:
        print(credits_line(c.datasets.augment(ds, similar_rows=SIMILAR_ROWS, estimate=True)), "(re-run with --go)")
        return
    r = c.datasets.augment(ds, similar_rows=SIMILAR_ROWS, idempotency_key="ns-expand-v1")
    final = c.datasets.wait_for_completion(r.dataset_id, timeout=3600)
    save_state(expanded_dataset=r.dataset_id)
    print(f"expanded dataset {r.dataset_id}: {final.status}, {final.row_count} rows")


def adapt_kwargs():
    return dict(
        column_mapping={"prompt": "prompt", "completion": "completion"},
        recipe_specification={"recipes": {"deduplication": True, "prompt_rephrase": False}},
        brand_controls={"blueprint": BLUEPRINT, "length": "concise",
                        "safety_categories": ["harassment", "hate", "violence", "self_harm", "sexual"]},
        translate=TRANSLATE,
        # Expand inside the same run: similar rows are generated from the seeds, then
        # adapted with the Blueprint together with them (translation applies to seeds only).
        expand={"similar_rows": SIMILAR_ROWS},
    )


def cmd_adapt(a):
    c, st = client(), load_state()
    ds = st.get("expanded_dataset") or st["seed_dataset"]
    if not a.go:
        print(credits_line(c.datasets.adapt(ds, estimate=True, **adapt_kwargs())), "(re-run with --go)")
        return
    run = c.datasets.adapt(ds, **adapt_kwargs())
    print("adapt run", run.run_id, "- waiting...")
    s = c.datasets.wait_for_completion(ds, timeout=3 * 3600)
    save_state(adapted_dataset=ds, adapt_run=run.run_id)
    print("adapt:", s.status)


POST_TRANSLATE = {"languages": ["hi", "bn", "ta", "te", "mr"], "sample_rate": 0.08}


def cmd_balance(a):
    """Second Adaptive Data run on the 28 genuine / verify-first seeds only, so the model
    sees enough non-scam offers. Same Blueprint; English/Hinglish/Hindi seeds."""
    import csv
    c, st = client(), load_state()
    src = BUILD / "seed_sft.jsonl"
    rows = [json.loads(l) for l in src.read_text(encoding="utf-8").splitlines() if l.strip()]
    sub = [r for r in rows if json.loads(r["completion"])["verdict"] != "SCAM"]
    path = BUILD / "seed_balance.csv"
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "lang", "prompt", "completion"])
        w.writeheader()
        w.writerows(sub)
    if "balance_dataset" not in st:
        ds = c.datasets.upload_file(str(path), name="naukrishield-seed-balance-v1",
                                    column_mapping={"prompt": "prompt", "completion": "completion"})
        wait_rows(c, ds.dataset_id)
        st = save_state(balance_dataset=ds.dataset_id)
    ds = st["balance_dataset"]
    kw = adapt_kwargs()
    kw["expand"] = {"similar_rows": BALANCE_SIMILAR_ROWS}
    kw["translate"] = {"languages": TRANSLATE["languages"], "sample_rate": 1.0}
    if not a.go:
        print(f"{len(sub)} balance seeds;", credits_line(c.datasets.adapt(ds, estimate=True, **kw)), "(re-run with --go)")
        return
    run = c.datasets.adapt(ds, **kw)
    print("balance adapt run", run.run_id, "- waiting...")
    s = c.datasets.wait_for_completion(ds, timeout=3 * 3600)
    print("balance adapt:", s.status)
    c.datasets.download(ds, file_format="jsonl").write_to_file(str(BUILD / "adapted_balance.jsonl"))
    save_state(balance_adapted=True)
    print("saved", BUILD / "adapted_balance.jsonl")


def cmd_translate(a):
    """Translate a share of the adapted (expanded) rows; adapt's own translate only covers the seeds."""
    c, st = client(), load_state()
    ds = st["adapted_dataset"]
    if not a.go:
        print(credits_line(c.datasets.translate(ds, estimate=True, **POST_TRANSLATE)), "(re-run with --go)")
        return
    r = c.datasets.translate(ds, idempotency_key="ns-translate-v1", **POST_TRANSLATE)
    final = c.datasets.wait_for_completion(r.dataset_id, timeout=3 * 3600)
    save_state(translated_dataset=r.dataset_id)
    print(f"translated dataset {r.dataset_id}: {final.status}, {final.row_count} rows")


def cmd_quality(a):
    c, st = client(), load_state()
    ev = c.datasets.custom_evals.create(st["adapted_dataset"], judge_prompt=QUALITY_RUBRIC, name="naukrishield-rubric-v1")
    print("custom eval", ev.custom_eval_id, "- waiting...")
    while True:
        e = c.datasets.custom_evals.get(ev.custom_eval_id, dataset_id=st["adapted_dataset"])
        if e.status in ("succeeded", "failed"):
            break
        time.sleep(15)
    save_state(quality={"before": e.score_before, "after": e.score_after,
                        "improvement_percent": e.improvement_percent, "rows": e.scored_rows})
    print(f"rubric before={e.score_before} after={e.score_after} improvement={e.improvement_percent}% on {e.scored_rows} rows")


def cmd_download(a):
    c, st = client(), load_state()
    out = BUILD / "adapted.jsonl"
    ds = st.get("translated_dataset") or st["adapted_dataset"]
    c.datasets.download(ds, file_format="jsonl").write_to_file(str(out))
    print("saved", out)


def extract_offer(prompt: str) -> str:
    """The offer is the last paragraph of the prompt, after a short "<label>:" header.

    Expand rewrites the instruction part and Translate translates the "Job offer:" label,
    so this works on position, not on the English label. The instructions are then
    replaced by the one canonical prompt (build_prompt), keeping train and eval identical.
    """
    tail = prompt.strip().rsplit("\n\n", 1)[-1].strip()
    head, sep, rest = tail.partition(":")
    if sep and len(head) <= 40 and "\n" not in head.strip():
        tail = rest.strip()
    return tail


def _ngrams(s: str, n: int = 5) -> set[str]:
    s = " ".join(s.lower().split())
    return {s[i:i + n] for i in range(max(0, len(s) - n + 1))}


def cmd_clean(a):
    """Keep only rows whose completion is valid schema JSON; drop near-copies of test offers."""
    rows = []
    for src in sorted(BUILD.glob("adapted*.jsonl")):  # adapted.jsonl + adapted_balance.jsonl
        rows += [json.loads(l) for l in src.read_text(encoding="utf-8").splitlines() if l.strip()]
    test = [json.loads(l)["text"] for l in (ROOT / "data/test/heldout.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    test_grams = [_ngrams(t) for t in test]
    kept, reasons, seen = [], {}, set()
    for r in rows:
        prompt = r.get("enhanced_prompt") or r.get("prompt") or r.get("original_prompt") or ""
        comp = r.get("enhanced_completion") or r.get("completion") or r.get("original_completion") or ""
        obj = parse_output(comp)
        errs = validate(obj)
        offer = extract_offer(prompt)
        if len(offer) < 40:
            reasons["no_offer_text"] = reasons.get("no_offer_text", 0) + 1
            continue
        if errs:
            reasons[errs[0]] = reasons.get(errs[0], 0) + 1
            continue
        g = _ngrams(offer)
        if any(len(g & tg) / max(1, len(g | tg)) > 0.5 for tg in test_grams):
            reasons["test_leak"] = reasons.get("test_leak", 0) + 1
            continue
        key = offer.lower()[:200]
        if key in seen:
            reasons["dup"] = reasons.get("dup", 0) + 1
            continue
        seen.add(key)
        kept.append({"prompt": build_prompt(offer), "completion": json.dumps(obj, ensure_ascii=False),
                     "verdict": obj["verdict"], "lang": r.get("target_language_code", "original"),
                     "script": dominant_script(offer)})
    # Rebalance: Expand drifted to Hindi-script scams. Cap SCAM rows, and within the cap prefer
    # scripts that are rarer in the pool so English/Hinglish and regional rows survive.
    import random
    rnd = random.Random(7)
    scams = [k for k in kept if k["verdict"] == "SCAM"]
    rest = [k for k in kept if k["verdict"] != "SCAM"]
    cap = max(SCAM_CAP_MIN, int(len(rest) * SCAM_RATIO))
    if len(scams) > cap:
        # round-robin across scripts so every language keeps a fair share of scam rows
        by_script: dict[str, list] = {}
        for k in scams:
            by_script.setdefault(k["script"], []).append(k)
        for v in by_script.values():
            rnd.shuffle(v)
        picked, i = [], 0
        while len(picked) < cap:
            for v in by_script.values():
                if i < len(v) and len(picked) < cap:
                    picked.append(v[i])
            i += 1
        reasons["scam_capped"] = len(scams) - cap
        scams = picked
    # genuine offers are the rarest class and drive false alarms: give them 2x weight
    genuine = [k for k in rest if k["verdict"] == "LIKELY_GENUINE"]
    kept = scams + rest + genuine
    rnd.shuffle(kept)
    out = BUILD / "train_clean.jsonl"
    with out.open("w", encoding="utf-8") as f:
        for k in kept:
            f.write(json.dumps(k, ensure_ascii=False) + "\n")
    import csv
    with (BUILD / "train_clean.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["prompt", "completion"])
        w.writeheader()
        w.writerows({"prompt": k["prompt"], "completion": k["completion"]} for k in kept)
    by_v = {}
    for k in kept:
        by_v[k["verdict"]] = by_v.get(k["verdict"], 0) + 1
    print(f"kept {len(kept)}/{len(rows)}  dropped={reasons}  verdicts={by_v}")
    if len(kept) < 1000:
        print("NOTE: AutoScientist needs >=1000 effective rows; GENERAL_ROWS augmentation is added at train time.")


def cmd_upload_clean(a):
    c = client()
    ds = c.datasets.upload_file(str(BUILD / "train_clean.csv"), name="naukrishield-train-clean-v1",
                                processing_mode="raw",
                                column_mapping={"prompt": "prompt", "completion": "completion"})
    n = wait_rows(c, ds.dataset_id)
    save_state(train_dataset=ds.dataset_id, train_rows=n)
    print(f"train dataset {ds.dataset_id}: {n} rows")


def cmd_train(a):
    c, st = client(), load_state()
    ds = st["train_dataset"]
    kw = dict(dataset_id=ds, model=BASE_MODEL, training_method="instruction",
              augmentation_general_rows=GENERAL_ROWS, max_iterations=MAX_ITERATIONS,
              target_win_rate=TARGET_WIN_RATE)  # columns inferred: raw upload canonicalises names
    if not a.go:
        print(f"Would start AutoScientist on {ds} ({st.get('train_rows')} rows) with {BASE_MODEL}, "
              f"+{GENERAL_ROWS} general rows, {MAX_ITERATIONS} iterations, target win rate {TARGET_WIN_RATE}.")
        try:
            rec = c.autoscientist.recommend_hyperparams(dataset_id=ds, model=BASE_MODEL)
            print("recommended hyperparams:", rec)
        except Exception as e:  # noqa: BLE001 - informational only
            print("(no recommendation:", e, ")")
        print("re-run with --go to start training (spends credits)")
        return
    run = c.autoscientist.create(idempotency_key="ns-train-v1", **kw)
    save_state(train_run=run.id)
    print("AutoScientist run", run.id, run.status)


def cmd_status(a):
    c, st = client(), load_state()
    run = c.autoscientist.get(st["train_run"])
    print(run.status, f"iter {run.iterations_completed}/{run.max_iterations}",
          "best_win_rate", run.best_win_rate, "download", run.download_available)
    save_state(train_status={"status": run.status, "best_win_rate": run.best_win_rate,
                             "iterations": run.iterations_completed})


def cmd_fetch_model(a):
    c, st = client(), load_state()
    run = c.autoscientist.get(st["train_run"])
    if run.status != "succeeded" or not run.download_available:
        sys.exit(f"not ready: {run.status}, download_available={run.download_available}")
    out = ROOT / "runs" / "best-checkpoint.tgz"
    with c.autoscientist.with_streaming_response.download(run.id) as resp:
        resp.stream_to_file(str(out))
    dest = ROOT / "model" / "adapter"
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(out) as t:
        t.extractall(dest, filter="data")
    save_state(best_win_rate=run.best_win_rate, model_dir=str(dest))
    print("checkpoint extracted to", dest, "| best win rate", run.best_win_rate)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage")
    p.add_argument("--go", action="store_true", help="actually spend credits")
    a = p.parse_args()
    fn = globals().get("cmd_" + a.stage.replace("-", "_"))
    if not fn:
        sys.exit(__doc__)
    fn(a)


if __name__ == "__main__":
    main()

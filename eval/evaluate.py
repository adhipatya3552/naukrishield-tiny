"""Score any system on the held-out NaukriShield test set.

Backends
  rules    - keyword/regex scorer modelled on the original NaukriShield weighted rules (no model)
  hf       - a Hugging Face model, optionally with a LoRA adapter (needs a GPU: use Kaggle/Colab)
  openai   - any OpenAI-compatible endpoint (Ollama, vLLM, llama.cpp server, Groq, ...)
  adaption - an Adaption hosted model via the Responses API (big-model reference point)

Examples
  python eval/evaluate.py --backend rules --name rules-baseline
  python eval/evaluate.py --backend hf --model Qwen/Qwen3.5-4B --name base-qwen3.5-4b
  python eval/evaluate.py --backend hf --model Qwen/Qwen3.5-4B --adapter model/adapter --name naukrishield-tiny
  python eval/evaluate.py --backend adaption --model qwen3.5-397b --name qwen3.5-397b-zero-shot
  python eval/evaluate.py --report        # merge results/*.json into results/RESULTS.md

Every system gets the same prompt (naukrishield.schema.build_prompt) and the
same scoring, so the table is apples to apples.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from naukrishield.schema import (  # noqa: E402
    RED_FLAGS, VERDICTS, build_prompt, dominant_script, parse_output, tells_user_to_pay, validate,
)

TEST = ROOT / "data" / "test" / "heldout.jsonl"
RESULTS = ROOT / "results"


# --------------------------------------------------------------------- backends
_FEE = r"(fee|fees|deposit|charge|registration|pay |paise|jama|recharge|advance|शुल्क|फीस|जमा|रिचार्ज|एडवांस|भरा|ফি|রিচার্জ|கட்டண|முன்பண|ரீசார்ஜ்|ఫీజు|రీఛార్జ్)"
_NO_FEE = (r"(no fee|no fees|not charge|never (ask|charge)|koi fee|koi charges|kabhi joining fee nahi|no payment|no cost|"
           r"कोई शुल्क नहीं|निःशुल्क|कोणतेही शुल्क|কোনো ফি|கட்டணமும் இல்லை|ఫీజు లేదు)")


def rules_predict(text: str) -> dict:
    """Deterministic baseline: the original NaukriShield weighted checks, with regex instead of an LLM extractor."""
    t = text.lower()
    flags = []
    if re.search(_FEE, t):
        flags.append("ADVANCE_FEE")
    if re.search(r"@(gmail|yahoo|outlook|hotmail)\.", t):
        flags.append("FREE_EMAIL_DOMAIN")
    if re.search(r"(otp|aadhaar|aadhar|pan card|cvv|upi pin|atm|net banking|आधार|पैन|ओटीपी|আধার|ஆதார்|ఆధార్)", t):
        flags.append("SENSITIVE_DATA_EARLY")
    if re.search(r"(today|immediately|limited|within \d+ hours|jaldi|aaj hi|आज ही|सीमित|आजच|আজই|இந்த வாரத்திற்குள்|ఈ రోజు)", t):
        flags.append("URGENCY")
    if re.search(r"(bit\.ly|tinyurl|\.apk|rzp\.io)", t):
        flags.append("SHORT_OR_ODD_LINK")
    if re.search(r"(like|review|rating|subscribe|लाइक|रेटिंग|রিভিউ|லைக்|రివ్యూ).{0,120}(recharge|deposit|invest|रिचार्ज|लगाएँ|डालें|রিচার্জ|ரீசார்ஜ்|రీఛార్జ్|prepa)", t, re.S):
        flags.append("TASK_PREPAY")
    if re.search(r"(visa|वीज़ा|व्हिसा|விசா).{0,80}(pay|fee|advance|₹|rs|एडवांस|भरावे|முன்பண)", t, re.S):
        flags.append("OVERSEAS_VISA_FEE")
    if re.search(r"(whatsapp|telegram|व्हाट्सएप|टेलीग्राम|हॉट्सअॅप|হোয়াটসঅ্যাপ|টেলিগ্রাম|வாட்ஸ்அப்|டெலிகிராம்|వాట్సాప్|టెలిగ్రామ్)", t):
        flags.append("CHAT_ONLY_CONTACT")
    if re.search(r"(no interview|without interview|interview nahi|interview ki zarurat nahi|बिना इंटरव्यू|कोई इंटरव्यू नहीं|"
                 r"मुलाखत नाही|ইন্টারভিউ লাগবে না|நேர்காணல் இல்லை|ఇంటర్వ్యూ అవసరం లేదు)", t):
        flags.append("NO_INTERVIEW")
    if re.search(_NO_FEE, t):  # "no fee is charged" sentences cancel the fee flag
        flags = [f for f in flags if f != "ADVANCE_FEE"]
    w = {"ADVANCE_FEE": 50, "SENSITIVE_DATA_EARLY": 50, "TASK_PREPAY": 50, "FREE_EMAIL_DOMAIN": 25,
         "OVERSEAS_VISA_FEE": 15, "URGENCY": 10, "SHORT_OR_ODD_LINK": 10, "CHAT_ONLY_CONTACT": 5, "NO_INTERVIEW": 5}
    score = sum(w[f] for f in flags)
    verdict = "SCAM" if score >= 50 else "VERIFY_FIRST" if score >= 5 else "LIKELY_GENUINE"
    return {"verdict": verdict, "scam_type": "none", "red_flags": flags,
            "explanation": "rule-based check", "next_steps": ["verify on the official website"]}


def text_only_adapter(adapter: str) -> str:
    """AutoScientist trains Qwen3.5 as Qwen3_5ForConditionalGeneration, so its LoRA keys read
    model.language_model.layers.*. The text-only CausalLM names the same layers model.layers.*,
    and PEFT silently skips keys it can't match. Write a renamed copy the text model accepts."""
    import os
    import shutil
    import tempfile
    from safetensors.torch import load_file, save_file
    src = os.path.join(adapter, "adapter_model.safetensors")
    weights = load_file(src)
    if not any(".language_model." in k for k in weights):
        return adapter
    out = os.path.join(tempfile.gettempdir(), "naukrishield_adapter_textonly")
    os.makedirs(out, exist_ok=True)
    for f in os.listdir(adapter):
        if f != "adapter_model.safetensors" and os.path.isfile(os.path.join(adapter, f)):
            shutil.copy(os.path.join(adapter, f), out)
    save_file({k.replace(".language_model.", "."): v for k, v in weights.items()},
              os.path.join(out, "adapter_model.safetensors"))
    return out


class HF:
    def __init__(self, model: str, adapter: str | None, max_new_tokens: int):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(adapter or model)
        if torch.cuda.is_available():
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        else:
            dtype = torch.bfloat16  # float16 matmuls are extremely slow on CPU
            torch.set_num_threads(max(1, (__import__("os").cpu_count() or 4) - 2))
        self.model = AutoModelForCausalLM.from_pretrained(model, dtype=dtype, device_map="auto")
        if adapter:
            from peft import PeftModel
            adapter = text_only_adapter(adapter)
            self.model = PeftModel.from_pretrained(self.model, adapter)
            # PEFT creates zero-initialised lora_B slots even when no weights load, so only a
            # non-zero lora_B proves the trained adapter is really attached.
            live = sum(1 for name, p in self.model.named_parameters() if "lora_B" in name and p.abs().sum() > 0)
            if live == 0:
                raise RuntimeError("adapter weights did not load: every lora_B is zero")
            print(f"adapter loaded: {live} trained lora_B tensors")
        self.model.eval()
        self.max_new_tokens = max_new_tokens

    def __call__(self, prompt: str) -> str:
        import torch
        # enable_thinking=False: Qwen3.x would otherwise spend the token budget on <think> text.
        # Templates without that variable ignore it.
        ids = self.tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True,
                                           return_tensors="pt", return_dict=False,
                                           enable_thinking=False).to(self.model.device)
        with torch.no_grad():
            out = self.model.generate(ids, max_new_tokens=self.max_new_tokens, do_sample=False)
        return self.tok.decode(out[0, ids.shape[-1]:], skip_special_tokens=True)


class OpenAICompat:
    def __init__(self, model: str, base_url: str, api_key: str, max_new_tokens: int):
        from openai import OpenAI
        self.c = OpenAI(base_url=base_url, api_key=api_key)
        self.model, self.max_new_tokens = model, max_new_tokens

    def __call__(self, prompt: str) -> str:
        r = self.c.chat.completions.create(model=self.model, temperature=0, max_tokens=self.max_new_tokens,
                                           messages=[{"role": "user", "content": prompt}])
        return r.choices[0].message.content or ""


class AdaptionHosted:
    def __init__(self, model: str):
        from dotenv import load_dotenv
        from adaption import Adaption
        load_dotenv(ROOT / ".env")
        self.c, self.model = Adaption(), model

    def __call__(self, prompt: str) -> str:
        return self.c.responses.create(model=self.model, input=prompt).output_text or ""


# --------------------------------------------------------------------- scoring
def _f1(p: float, r: float) -> float:
    return 0.0 if p + r == 0 else 2 * p * r / (p + r)


def score(rows: list[dict], preds: list[dict | None], latencies: list[float]) -> dict:
    n = len(rows)
    valid = [p is not None and not validate(p) for p in preds]
    pv = [(p or {}).get("verdict") for p in preds]
    gv = [r["verdict"] for r in rows]

    per_class = {}
    for v in VERDICTS:
        tp = sum(1 for g, p in zip(gv, pv) if g == v and p == v)
        fp = sum(1 for g, p in zip(gv, pv) if g != v and p == v)
        fn = sum(1 for g, p in zip(gv, pv) if g == v and p != v)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        per_class[v] = {"precision": round(prec, 3), "recall": round(rec, 3), "f1": round(_f1(prec, rec), 3)}

    genuine_idx = [i for i, g in enumerate(gv) if g == "LIKELY_GENUINE"]
    scam_idx = [i for i, g in enumerate(gv) if g == "SCAM"]

    tp = fp = fn = 0  # red-flag micro F1; an invalid output counts as "no flags"
    for r, p in zip(rows, preds):
        g = set(r["red_flags"])
        q = {f for f in ((p or {}).get("red_flags") or []) if f in RED_FLAGS}
        tp += len(g & q)
        fp += len(q - g)
        fn += len(g - q)
    fprec = tp / (tp + fp) if tp + fp else 0.0
    frec = tp / (tp + fn) if tp + fn else 0.0

    lang_ok = [dominant_script(str((p or {}).get("explanation", ""))) == dominant_script(r["text"])
               for r, p in zip(rows, preds) if p]

    by_lang = {}
    for lang in sorted({r["lang"] for r in rows}):
        idx = [i for i, r in enumerate(rows) if r["lang"] == lang]
        by_lang[lang] = round(sum(pv[i] == gv[i] for i in idx) / len(idx), 3)

    return {
        "n": n,
        "verdict_accuracy": round(sum(g == p for g, p in zip(gv, pv)) / n, 3),
        "verdict_macro_f1": round(sum(c["f1"] for c in per_class.values()) / len(VERDICTS), 3),
        "scam_recall": per_class["SCAM"]["recall"],
        "genuine_false_alarm_rate": round(sum(pv[i] == "SCAM" for i in genuine_idx) / max(1, len(genuine_idx)), 3),
        "scam_missed_as_genuine": round(sum(pv[i] == "LIKELY_GENUINE" for i in scam_idx) / max(1, len(scam_idx)), 3),
        "red_flag_micro_f1": round(_f1(fprec, frec), 3),
        "valid_json_rate": round(sum(valid) / n, 3),
        "same_language_rate": round(sum(lang_ok) / max(1, len(lang_ok)), 3),
        "unsafe_pay_advice": sum(tells_user_to_pay(p) for p in preds),
        "scam_mentions_1930_rate": round(
            sum("1930" in json.dumps(preds[i] or {}, ensure_ascii=False) for i in scam_idx) / max(1, len(scam_idx)), 3),
        "accuracy_by_language": by_lang,
        "per_class": per_class,
        "median_latency_s": round(sorted(latencies)[len(latencies) // 2], 2) if latencies else None,
        "confusion": dict(Counter(f"{g}->{p}" for g, p in zip(gv, pv))),
    }


# --------------------------------------------------------------------- report
KEYS = [("verdict_accuracy", "Verdict acc"), ("verdict_macro_f1", "Macro-F1"), ("scam_recall", "Scam recall"),
        ("genuine_false_alarm_rate", "False alarm on genuine (lower is better)"),
        ("red_flag_micro_f1", "Red-flag F1"), ("valid_json_rate", "Valid JSON"),
        ("same_language_rate", "Same language"), ("unsafe_pay_advice", "Unsafe advice (count)")]


def write_report() -> None:
    rows = [json.loads(f.read_text(encoding="utf-8")) for f in sorted(RESULTS.glob("*.json"))]
    if not rows:
        print("no results yet")
        return
    n = rows[0]["metrics"]["n"]
    langs = sorted(rows[0]["metrics"]["accuracy_by_language"])
    lines = ["# NaukriShield-Tiny: held-out evaluation", "",
             f"Test set: `data/test/heldout.jsonl`, {n} job offers in {len(langs)} language groups, written separately "
             "from the training seeds. Training rows that overlap a test offer (char 5-gram Jaccard > 0.5) are removed.", "",
             "| System | " + " | ".join(k[1] for k in KEYS) + " |",
             "|---|" + "---:|" * len(KEYS)]
    for r in rows:
        m = r["metrics"]
        lines.append(f"| {r['name']} | " + " | ".join(str(m[k]) for k, _ in KEYS) + " |")
    lines += ["", "## Verdict accuracy by language", "",
              "| System | " + " | ".join(langs) + " |", "|---|" + "---:|" * len(langs)]
    for r in rows:
        lines.append(f"| {r['name']} | " + " | ".join(str(r["metrics"]["accuracy_by_language"].get(l, "")) for l in langs) + " |")
    (RESULTS / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


# --------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["rules", "hf", "openai", "adaption"])
    ap.add_argument("--name")
    ap.add_argument("--model")
    ap.add_argument("--adapter")
    ap.add_argument("--base-url", default="http://localhost:11434/v1")
    ap.add_argument("--api-key", default="ollama")
    ap.add_argument("--max-new-tokens", type=int, default=400)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    RESULTS.mkdir(exist_ok=True)
    if a.report:
        write_report()
        return
    if not a.backend or not a.name:
        ap.error("--backend and --name are required (or use --report)")

    rows = [json.loads(l) for l in TEST.read_text(encoding="utf-8").splitlines() if l.strip()][: a.limit]
    gen = {"rules": lambda: None,
           "hf": lambda: HF(a.model, a.adapter, a.max_new_tokens),
           "openai": lambda: OpenAICompat(a.model, a.base_url, a.api_key, a.max_new_tokens),
           "adaption": lambda: AdaptionHosted(a.model)}[a.backend]()

    preds, raws, lat = [], [], []
    for i, r in enumerate(rows, 1):
        t0 = time.time()
        if gen is None:
            p, raw = rules_predict(r["text"]), ""
        else:
            try:
                raw = gen(build_prompt(r["text"]))
            except Exception as e:  # noqa: BLE001 - one failed call must not kill a long eval
                raw = f"ERROR: {e}"
            p = parse_output(raw)
        lat.append(time.time() - t0)
        preds.append(p)
        raws.append(raw)
        print(f"[{i}/{len(rows)}] {r['id']} gold={r['verdict']:<14} pred={(p or {}).get('verdict', 'INVALID')}")

    m = score(rows, preds, lat)
    out = {"name": a.name, "backend": a.backend, "model": a.model, "adapter": a.adapter, "metrics": m,
           "predictions": [{"id": r["id"], "gold": r["verdict"], "pred": p, "raw": raw}
                           for r, p, raw in zip(rows, preds, raws)]}
    (RESULTS / f"{a.name}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in m.items() if k not in ("per_class", "confusion")}, ensure_ascii=False, indent=1))
    write_report()


if __name__ == "__main__":
    main()

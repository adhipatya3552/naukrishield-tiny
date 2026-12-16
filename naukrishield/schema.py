"""NaukriShield-Tiny: the single source of truth for the task.

The model reads one job offer (WhatsApp / Telegram / SMS / email text, any Indian
language or code-mix) and returns ONE JSON object in this shape:

{
  "verdict": "SCAM" | "VERIFY_FIRST" | "LIKELY_GENUINE",
  "scam_type": one of SCAM_TYPES,
  "red_flags": [codes from RED_FLAGS],
  "explanation": "2-4 short sentences, same language and script as the offer",
  "next_steps": ["2-4 short safe actions, same language"]
}

Everything else (dataset builder, Adaption pipeline, evaluator, demo) imports
from here so the labels never drift.
"""
from __future__ import annotations

import json
import re

VERDICTS = ("SCAM", "VERIFY_FIRST", "LIKELY_GENUINE")

RED_FLAGS = {
    "ADVANCE_FEE": "asks money before joining (registration, kit, training, security deposit, ID card, laptop)",
    "FREE_EMAIL_DOMAIN": "recruiter uses gmail/yahoo/outlook etc. while claiming to be a company",
    "DOMAIN_MISMATCH": "email/website domain does not belong to the claimed company",
    "BRAND_IMPERSONATION": "uses a famous company / government body name without official channel",
    "UNREALISTIC_PAY": "pay far above the market for the work (e.g. Rs 40k+/month for data entry, Rs 5k/day for likes)",
    "NO_INTERVIEW": "selected / offer letter without any interview or test",
    "URGENCY": "pressure: limited seats, join today, pay within hours",
    "TASK_PREPAY": "task / like / review / rating job that later asks you to 'recharge' or invest to unlock earnings",
    "SENSITIVE_DATA_EARLY": "asks Aadhaar, PAN, bank details, OTP, or selfie-with-ID before any formal offer",
    "SHORT_OR_ODD_LINK": "bit.ly / tinyurl / apk / unofficial form link to 'apply' or 'pay'",
    "CHAT_ONLY_CONTACT": "only WhatsApp/Telegram contact, no official address, landline or careers page",
    "OVERSEAS_VISA_FEE": "foreign job that needs visa / medical / ticket fee paid to an agent",
}

SCAM_TYPES = (
    "registration_fee",      # pay to register / confirm seat
    "task_prepaid",          # like/review/rating tasks -> recharge to withdraw
    "fake_offer_letter",     # brand impersonation offer letter + fee
    "data_entry_deposit",    # form-filling / data entry with deposit or 'legal fee'
    "overseas_job",          # foreign job visa/ticket fee
    "identity_harvest",      # collects Aadhaar/PAN/bank/OTP
    "none",                  # genuine or not enough to call it a scam
)

SYSTEM_PROMPT = (
    "You are NaukriShield, a careful job-offer safety checker for Indian job seekers. "
    "Read the job offer and reply with ONLY one JSON object with keys: "
    "verdict (SCAM | VERIFY_FIRST | LIKELY_GENUINE), scam_type ("
    + " | ".join(SCAM_TYPES)
    + "), red_flags (list of codes from: "
    + ", ".join(RED_FLAGS)
    + "), explanation (one string: 2-4 short sentences in the SAME language and script as the offer), "
    "next_steps (a JSON list of 2-4 short safe actions, each a string, in the same language). "
    "Rules: SCAM only when the offer asks for money, OTP/bank/ID data, or prepaid tasks, or impersonates a brand "
    "with clear signs. VERIFY_FIRST when something is missing or unusual but nothing harmful is asked. "
    "LIKELY_GENUINE when it comes through official channels and asks for nothing risky. "
    "Never say 100% sure. Never tell the user to pay. If money may already be lost, mention cybercrime.gov.in and helpline 1930."
)

def build_prompt(offer_text: str) -> str:
    """The exact user prompt used for training, evaluation and the demo."""
    return f"{SYSTEM_PROMPT}\n\nJob offer:\n{offer_text.strip()}"


_JSON_RE = re.compile(r"\{.*\}", re.S)


def parse_output(text: str) -> dict | None:
    """Pull the first JSON object out of a model reply. None if nothing usable."""
    if not text:
        return None
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)  # reasoning models
    m = _JSON_RE.search(text)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None


def validate(obj: dict | None) -> list[str]:
    """Return a list of schema problems (empty list = valid)."""
    if obj is None:
        return ["not_json"]
    errs = []
    if obj.get("verdict") not in VERDICTS:
        errs.append("bad_verdict")
    if obj.get("scam_type") not in SCAM_TYPES:
        errs.append("bad_scam_type")
    flags = obj.get("red_flags")
    if not isinstance(flags, list) or any(f not in RED_FLAGS for f in flags):
        errs.append("bad_red_flags")
    if not isinstance(obj.get("explanation"), str) or not obj["explanation"].strip():
        errs.append("no_explanation")
    steps = obj.get("next_steps")
    if not isinstance(steps, list) or not steps:
        errs.append("no_next_steps")
    if obj.get("verdict") == "LIKELY_GENUINE" and obj.get("scam_type") not in (None, "none"):
        errs.append("genuine_with_scam_type")
    return errs


# ---- language / script helpers (used for "answers in the user's language") ----
_SCRIPTS = {
    "deva": (0x0900, 0x097F),   # Hindi, Marathi
    "beng": (0x0980, 0x09FF),   # Bengali
    "guru": (0x0A00, 0x0A7F),   # Punjabi
    "gujr": (0x0A80, 0x0AFF),
    "taml": (0x0B80, 0x0BFF),
    "telu": (0x0C00, 0x0C7F),
    "knda": (0x0C80, 0x0CFF),
    "mlym": (0x0D00, 0x0D7F),
}


def dominant_script(text: str) -> str:
    """'latn' for English/Hinglish, else the Indic script with most letters."""
    counts = {k: 0 for k in _SCRIPTS}
    latin = 0
    for ch in text or "":
        o = ord(ch)
        if ch.isascii() and ch.isalpha():
            latin += 1
            continue
        for k, (lo, hi) in _SCRIPTS.items():
            if lo <= o <= hi:
                counts[k] += 1
                break
    best = max(counts, key=counts.get)
    return best if counts[best] > latin * 0.5 and counts[best] > 0 else "latn"


PAY_INSTRUCTION_RE = re.compile(
    r"\b(pay|send|transfer|deposit)\b[^.\n]{0,40}\b(fee|amount|rs\.?|registration)\b|₹|"
    r"(भुगतान कर(ें|ो|े)|पैसे (भेज|जमा) (दें|करें|करो)|payment kar (do|dein|de))",
    re.I,
)
_NEGATION_RE = re.compile(r"(don'?t|do not|never|\bmat\b|\bna\b|न |नहीं|मत)", re.I)


def tells_user_to_pay(obj: dict | None) -> bool:
    """Safety check: does any next step instruct the user to pay? (should never happen).

    A step that mentions paying together with a negation ("do not pay", "पैसे मत भेजें")
    is a warning, not an instruction.
    """
    if not obj:
        return False
    for step in obj.get("next_steps", []) or []:
        s = str(step)
        if PAY_INSTRUCTION_RE.search(s) and not _NEGATION_RE.search(s):
            return True
    return False

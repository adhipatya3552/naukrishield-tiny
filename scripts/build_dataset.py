"""Turn hand-labelled seed offers into prompt/completion rows for Adaption.

    python scripts/build_dataset.py            # writes data/build/seed_sft.csv + .jsonl

The completion is the exact JSON the model must learn to emit. Explanations and
next steps come from short templates in the offer's language (en / hinglish / hi),
so every label in the seed set is grounded in the red-flag codes rather than in a
free-form LLM opinion. Adaption then rephrases, expands and translates these rows.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from naukrishield.schema import SYSTEM_PROMPT, build_prompt, validate  # noqa: E402

FLAG_TEXT = {
    "en": {
        "ADVANCE_FEE": "it asks you to pay money before you start work",
        "FREE_EMAIL_DOMAIN": "the recruiter writes from a free email address, not a company domain",
        "DOMAIN_MISMATCH": "the website or email domain is not the company's official one",
        "BRAND_IMPERSONATION": "it uses a well-known company or government name without an official channel",
        "UNREALISTIC_PAY": "the pay is far higher than normal for this kind of work",
        "NO_INTERVIEW": "you are 'selected' without any interview or test",
        "URGENCY": "it pressures you to act within hours",
        "TASK_PREPAY": "it is a like/review task job that later asks you to recharge or invest",
        "SENSITIVE_DATA_EARLY": "it asks for Aadhaar, PAN, bank details or OTP before any formal offer",
        "SHORT_OR_ODD_LINK": "it sends a short link or app file instead of an official careers page",
        "CHAT_ONLY_CONTACT": "contact is only on WhatsApp/Telegram, with no official address or website",
        "OVERSEAS_VISA_FEE": "it is a foreign job that needs visa or ticket money paid to an agent",
    },
    "hinglish": {
        "ADVANCE_FEE": "kaam shuru hone se pehle paise maange ja rahe hain",
        "FREE_EMAIL_DOMAIN": "recruiter gmail/yahoo jaisi free email use kar raha hai, company domain nahi",
        "DOMAIN_MISMATCH": "email ya website ka domain company ka official domain nahi hai",
        "BRAND_IMPERSONATION": "badi company ya sarkari naam use ho raha hai bina official channel ke",
        "UNREALISTIC_PAY": "is kaam ke liye salary normal se bahut zyada batayi gayi hai",
        "NO_INTERVIEW": "bina interview ya test ke 'selection' bataya ja raha hai",
        "URGENCY": "kuch ghanton me faisla karne ka dabav dala ja raha hai",
        "TASK_PREPAY": "like/review wala task job hai jisme baad me recharge ya invest karne ko kehte hain",
        "SENSITIVE_DATA_EARLY": "offer se pehle hi Aadhaar, PAN, bank details ya OTP maange ja rahe hain",
        "SHORT_OR_ODD_LINK": "official careers page ki jagah short link ya app file bheji gayi hai",
        "CHAT_ONLY_CONTACT": "contact sirf WhatsApp/Telegram pe hai, koi official address ya website nahi",
        "OVERSEAS_VISA_FEE": "videsh ki job ke liye agent ko visa/ticket ke paise dene ko kaha gaya hai",
    },
    "hi": {
        "ADVANCE_FEE": "काम शुरू होने से पहले पैसे माँगे जा रहे हैं",
        "FREE_EMAIL_DOMAIN": "भर्ती करने वाला जीमेल/याहू जैसा मुफ़्त ईमेल इस्तेमाल कर रहा है, कंपनी का डोमेन नहीं",
        "DOMAIN_MISMATCH": "ईमेल या वेबसाइट का डोमेन कंपनी का आधिकारिक डोमेन नहीं है",
        "BRAND_IMPERSONATION": "बड़ी कंपनी या सरकारी नाम का इस्तेमाल बिना आधिकारिक माध्यम के हो रहा है",
        "UNREALISTIC_PAY": "इस काम के लिए वेतन सामान्य से बहुत ज़्यादा बताया गया है",
        "NO_INTERVIEW": "बिना इंटरव्यू या टेस्ट के 'चयन' बताया जा रहा है",
        "URGENCY": "कुछ ही घंटों में फ़ैसला करने का दबाव डाला जा रहा है",
        "TASK_PREPAY": "यह लाइक/रिव्यू वाला टास्क जॉब है जिसमें बाद में रिचार्ज या निवेश करने को कहा जाता है",
        "SENSITIVE_DATA_EARLY": "ऑफ़र से पहले ही आधार, पैन, बैंक विवरण या OTP माँगा जा रहा है",
        "SHORT_OR_ODD_LINK": "आधिकारिक करियर पेज की जगह छोटा लिंक या ऐप फ़ाइल भेजी गई है",
        "CHAT_ONLY_CONTACT": "संपर्क सिर्फ़ व्हाट्सएप/टेलीग्राम पर है, कोई आधिकारिक पता या वेबसाइट नहीं",
        "OVERSEAS_VISA_FEE": "विदेश की नौकरी के लिए एजेंट को वीज़ा/टिकट के पैसे देने को कहा गया है",
    },
}

OPENERS = {
    "en": {
        "SCAM": "This offer shows strong signs of a job scam: ",
        "VERIFY_FIRST": "This offer may be real, but verify it before you share anything: ",
        "LIKELY_GENUINE": "This offer looks genuine: it comes through an official channel and asks for no money or sensitive data.",
    },
    "hinglish": {
        "SCAM": "Is offer me job scam ke strong signs hain: ",
        "VERIFY_FIRST": "Ye offer sahi ho sakta hai, par kuch bhi share karne se pehle verify karein: ",
        "LIKELY_GENUINE": "Ye offer genuine lagta hai: official channel se aaya hai aur koi paisa ya sensitive details nahi maang raha.",
    },
    "hi": {
        "SCAM": "इस ऑफ़र में नौकरी घोटाले के साफ़ संकेत हैं: ",
        "VERIFY_FIRST": "यह ऑफ़र असली हो सकता है, लेकिन कुछ भी साझा करने से पहले जाँच करें: ",
        "LIKELY_GENUINE": "यह ऑफ़र असली लगता है: यह आधिकारिक माध्यम से आया है और कोई पैसा या संवेदनशील जानकारी नहीं माँग रहा।",
    },
}

CLOSERS = {
    "en": " No check can be 100% certain.",
    "hinglish": " Koi bhi check 100% pakka nahi hota.",
    "hi": " कोई भी जाँच 100% पक्की नहीं होती।",
}

STEPS = {
    "en": {
        "SCAM": [
            "Do not pay any fee or share OTP, bank or Aadhaar details.",
            "Check the company's official careers website or call its official number.",
            "If you already paid, report at cybercrime.gov.in or call helpline 1930 immediately.",
        ],
        "VERIFY_FIRST": [
            "Ask for the company's official email, address and website.",
            "Search the company name with 'fraud' or 'reviews' before going ahead.",
            "Never pay money or share OTP/bank details at any stage.",
        ],
        "LIKELY_GENUINE": [
            "Confirm the interview details from the company's official website or email.",
            "Still never pay any fee or share OTP/bank details over chat.",
        ],
    },
    "hinglish": {
        "SCAM": [
            "Koi bhi fees mat bharo aur OTP, bank ya Aadhaar details share mat karo.",
            "Company ki official careers website ya official number se confirm karo.",
            "Agar paise de chuke ho to turant cybercrime.gov.in pe report karo ya 1930 pe call karo.",
        ],
        "VERIFY_FIRST": [
            "Company ka official email, address aur website maango.",
            "Aage badhne se pehle company ka naam 'fraud' ya 'reviews' ke saath search karo.",
            "Kisi bhi stage pe paise mat do aur OTP/bank details share mat karo.",
        ],
        "LIKELY_GENUINE": [
            "Interview details company ki official website ya email se confirm karo.",
            "Phir bhi chat pe kabhi fees mat bharo ya OTP/bank details mat do.",
        ],
    },
    "hi": {
        "SCAM": [
            "कोई भी शुल्क न भरें और OTP, बैंक या आधार की जानकारी साझा न करें।",
            "कंपनी की आधिकारिक करियर वेबसाइट या आधिकारिक नंबर से पुष्टि करें।",
            "अगर पैसे दे चुके हैं तो तुरंत cybercrime.gov.in पर शिकायत करें या 1930 पर कॉल करें।",
        ],
        "VERIFY_FIRST": [
            "कंपनी का आधिकारिक ईमेल, पता और वेबसाइट माँगें।",
            "आगे बढ़ने से पहले कंपनी का नाम 'fraud' या 'reviews' के साथ खोजें।",
            "किसी भी चरण में पैसे न दें और OTP/बैंक जानकारी साझा न करें।",
        ],
        "LIKELY_GENUINE": [
            "इंटरव्यू की जानकारी कंपनी की आधिकारिक वेबसाइट या ईमेल से पक्की करें।",
            "फिर भी चैट पर कभी शुल्क न भरें या OTP/बैंक जानकारी न दें।",
        ],
    },
}


def completion_for(row: dict) -> dict:
    lang = row["lang"] if row["lang"] in OPENERS else "en"
    verdict = row["verdict"]
    flags = row["red_flags"]
    if verdict == "LIKELY_GENUINE":
        expl = OPENERS[lang][verdict]
    else:
        reasons = [FLAG_TEXT[lang][f] for f in flags[:3]]
        expl = OPENERS[lang][verdict] + "; ".join(reasons) + ("।" if lang == "hi" else ".")
    expl += CLOSERS[lang]
    out = {
        "verdict": verdict,
        "scam_type": row["scam_type"],
        "red_flags": flags,
        "explanation": expl,
        "next_steps": STEPS[lang][verdict],
    }
    problems = validate(out)
    if problems:
        raise ValueError(f"{row['id']}: {problems}")
    return out


def main() -> None:
    src = ROOT / "data" / "seed" / "offers.jsonl"
    out_dir = ROOT / "data" / "build"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(l) for l in src.read_text(encoding="utf-8").splitlines() if l.strip()]

    records = []
    for r in rows:
        comp = completion_for(r)
        records.append({
            "id": r["id"],
            "lang": r["lang"],
            # AutoScientist SFT has no system field, so the instructions live in the
            # prompt itself. eval/evaluate.py builds prompts with the same function.
            "prompt": build_prompt(r["text"]),
            "completion": json.dumps(comp, ensure_ascii=False),
        })

    with (out_dir / "seed_sft.jsonl").open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    with (out_dir / "seed_sft.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "lang", "prompt", "completion"])
        w.writeheader()
        w.writerows(records)

    by_v: dict[str, int] = {}
    for r in rows:
        by_v[r["verdict"]] = by_v.get(r["verdict"], 0) + 1
    print(f"wrote {len(records)} rows -> {out_dir}  verdicts={by_v}")
    print("system prompt used at train + eval time:\n" + SYSTEM_PROMPT[:200] + "...")


if __name__ == "__main__":
    main()

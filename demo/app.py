"""NaukriShield demo: paste a job offer -> verdict, red flags, advice in your language.

    pip install streamlit
    streamlit run demo/app.py

Backends (sidebar):
  * Fine-tuned model (HF + LoRA adapter, needs a GPU), or
  * any OpenAI-compatible server (e.g. the adapter merged and served by vLLM / Ollama), or
  * offline rule checks (no model; this is the old NaukriShield baseline).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))
from evaluate import HF, OpenAICompat, rules_predict  # noqa: E402
from naukrishield.schema import RED_FLAGS, build_prompt, parse_output, validate  # noqa: E402

EXAMPLES = {
    "Hinglish task scam": "Ghar baithe Instagram reels like karke Rs 2500-6000 daily kamao. Telegram pe join karo. "
                          "First 5 task free, phir Rs 1500 ka merchant task lena hoga, 35% bonus ke saath paisa wapas.",
    "Hindi fake govt job": "आपका चयन बिजली विभाग में लाइनमैन पद पर हुआ है, वेतन ₹28,000। नियुक्ति पत्र के लिए ₹3,800 "
                           "सत्यापन शुल्क आज शाम 5 बजे तक फ़ोनपे करें।",
    "Genuine interview": "Reminder: Your interview for Sales Officer at Asian Paints is on Wednesday 11:00 AM at Asian "
                         "Paints House, Santacruz East. Invitation sent from recruitment@asianpaints.com. No fees are charged.",
    "Unclear (verify)": "Need an office boy for a CA firm in Karol Bagh, Rs 12,500. Send name and area on this WhatsApp number.",
}

st.set_page_config(page_title="NaukriShield", page_icon="🛡️")
st.title("🛡️ NaukriShield")
st.caption("Check a job offer before you pay, share documents or click a link. Works in English, Hinglish and Indian languages.")

with st.sidebar:
    backend = st.radio("Model", ["Offline rules (no model)", "Fine-tuned model (local GPU)", "OpenAI-compatible server"])
    base = st.text_input("Base model", "Qwen/Qwen3.5-4B")
    adapter = st.text_input("Adapter (folder or HF repo)", str(ROOT / "model" / "adapter"))
    url = st.text_input("Server URL", "http://localhost:11434/v1")
    served = st.text_input("Served model name", "naukrishield-tiny")


@st.cache_resource(show_spinner="Loading model...")
def load_hf(base: str, adapter: str):
    return HF(base, adapter or None, 400)


pick = st.selectbox("Try an example", ["(type your own)"] + list(EXAMPLES))
text = st.text_area("Job offer text", EXAMPLES.get(pick, ""), height=160)

if st.button("Check this offer", type="primary") and text.strip():
    with st.spinner("Checking..."):
        if backend.startswith("Offline"):
            res, raw = rules_predict(text), ""
        else:
            gen = load_hf(base, adapter) if backend.startswith("Fine") else OpenAICompat(served, url, "none", 400)
            raw = gen(build_prompt(text))
            res = parse_output(raw)
    if not res or validate(res):
        st.error("The model did not return a valid answer. Raw output below.")
        st.code(raw)
        st.stop()
    colour = {"SCAM": "red", "VERIFY_FIRST": "orange", "LIKELY_GENUINE": "green"}[res["verdict"]]
    label = {"SCAM": "Likely SCAM", "VERIFY_FIRST": "Verify before you trust it", "LIKELY_GENUINE": "Looks genuine"}[res["verdict"]]
    st.markdown(f"## :{colour}[{label}]")
    if res.get("scam_type") not in (None, "none"):
        st.write("**Pattern:**", res["scam_type"].replace("_", " "))
    st.write(res["explanation"])
    if res["red_flags"]:
        st.write("**Red flags:**")
        for f in res["red_flags"]:
            st.write(f"- `{f}`: {RED_FLAGS.get(f, '')}")
    st.write("**What to do:**")
    for s in res["next_steps"]:
        st.write("-", s)
    with st.expander("Raw JSON"):
        st.code(json.dumps(res, ensure_ascii=False, indent=2), language="json")

st.divider()
st.caption("A first-line warning, not a guarantee. If you already paid money: cybercrime.gov.in or call 1930.")

---
license: apache-2.0
base_model: Qwen/Qwen3.5-4B
library_name: peft
language: [en, hi, bn, ta, te, mr]
tags: [scam-detection, job-scams, india, multilingual, lora, adaption, autoscientist]
datasets: [adhipatya03/naukrishield-job-offers]
pipeline_tag: text-generation
---

# NaukriShield-Tiny

**A 4B model that reads a job offer you got on WhatsApp, Telegram, SMS or email and tells you, in your own language, whether it looks like a scam, why, and what to do next.**

Fake job offers are one of India's most common online frauds. They typically ask for a "registration fee", a refundable "laptop deposit", or a prepaid "task recharge", or they ask for your Aadhaar, PAN and OTP before any interview. Most victims are first-time job seekers who read these messages in Hindi, Hinglish or a regional language. General chat models answer in English, hedge, and often can't tell a real walk-in drive from a fake one.

NaukriShield-Tiny is a LoRA adapter on **Qwen3.5-4B**, trained end to end with **Adaption** (Adaptive Data + AutoScientist). It is small enough to run on a laptop or a phone-class device, so the user's private messages never need to leave their device.

## What it outputs

One JSON object:

```json
{
  "verdict": "SCAM | VERIFY_FIRST | LIKELY_GENUINE",
  "scam_type": "registration_fee | task_prepaid | fake_offer_letter | data_entry_deposit | overseas_job | identity_harvest | none",
  "red_flags": ["ADVANCE_FEE", "FREE_EMAIL_DOMAIN", "..."],
  "explanation": "2-4 sentences, in the same language and script as the offer",
  "next_steps": ["safe actions; for scams: cybercrime.gov.in / helpline 1930"]
}
```

There are 12 red-flag codes: `ADVANCE_FEE`, `FREE_EMAIL_DOMAIN`, `DOMAIN_MISMATCH`, `BRAND_IMPERSONATION`, `UNREALISTIC_PAY`, `NO_INTERVIEW`, `URGENCY`, `TASK_PREPAY`, `SENSITIVE_DATA_EARLY`, `SHORT_OR_ODD_LINK`, `CHAT_ONLY_CONTACT` and `OVERSEAS_VISA_FEE`.

## Results (held-out test set)

There are 80 job offers in English, Hinglish, Hindi, Bengali, Tamil, Marathi and Telugu. I wrote them separately from the training seeds, with different companies and different wording. Any training row that overlaps a test offer is removed (character 5-gram Jaccard > 0.5). Every system gets the identical prompt.

**AutoScientist head-to-head:** the tuned model beat base Qwen3.5-4B in **73.5%** of judged comparisons (best of 3 iterations).

| System | Verdict acc | Macro-F1 | Scam recall | False alarm on genuine | Red-flag F1 | Valid JSON | Same language |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen3.5-397B zero-shot (reference, ~100x larger) | 0.925 | 0.902 | 1.0 | 0.0 | 0.87 | 1.0 | 0.988 |
| Rules baseline (original NaukriShield) | 0.80 | 0.791 | 0.775 | 0.105 | 0.695 | 1.0 | 0.637 |
| Qwen3.5-4B base zero-shot | 0.825 | 0.796 | 0.975 | 0.0 | 0.751 | 0.988 | 0.962 |
| **NaukriShield-Tiny (this model)** | **0.938** | **0.978** | 0.875 | 0.0 | **0.807** | 0.938 | **1.0** |

All rows were measured on a Colab T4 GPU with `eval/kaggle_eval.ipynb`. Full per-offer predictions are in `results/`.

**What changed with tuning:** verdict accuracy went from 82.5% to **93.8%** (+11.3 points), macro-F1 from 0.796 to **0.978**, and red-flag F1 from 0.751 to 0.807. The answer now comes back in the offer's own language and script **100%** of the time, up from 96.2%. That beats the 397B reference (92.5%) on verdict accuracy, with a model about 100x smaller. False alarms on genuine offers stayed at 0%, and no answer told the user to pay.

**Where it still fails:** all 75 complete answers had the correct verdict. The other 5 (2 Tamil, 2 Telugu, 1 Bengali, all scams) were cut off at the 400-token output limit, because Indic scripts use far more tokens per word, and one of them looped on a repeated word. Each truncated answer had already written the correct `"verdict": "SCAM"` before it was cut, but the evaluation scores it as invalid JSON. That is why scam recall reads 0.875 and valid JSON 0.938. Allow 700+ new tokens for regional languages.

| Language | Base 4B | NaukriShield-Tiny |
|---|---:|---:|
| English | 0.882 | **1.0** |
| Hindi | 0.615 | **1.0** |
| Hinglish | 0.882 | **1.0** |
| Marathi | 1.0 | 1.0 |
| Bengali | 0.75 | 0.75 |
| Tamil | 0.75 | 0.5 |
| Telugu | 0.75 | 0.5 |

Bengali, Tamil, Telugu and Marathi have only 4 test offers each, and the Tamil and Telugu drops are entirely the truncation issue above.

**Dataset quality (Adaption custom rubric, 0-10):** adapted rows scored 5.6 on 99 sampled rows.

- **Base model:** Qwen3.5-4B zero-shot, given the same instructions.
- **Rules baseline:** the original NaukriShield weighted checks (advance fee, free-mail sender, UPI, urgency) re-implemented with regex. I wrote its patterns with the test set in view, so treat it as an optimistic baseline.

## How it was built (Adaption pipeline)

1. **Seeds.** 60 job offers (scam, verify-first and genuine) that I wrote and labelled by hand in English, Hinglish and Hindi. Each completion is generated from the labels by `scripts/build_dataset.py`, so every explanation is grounded in the red-flag codes.
2. **Adaptive Data.** One `datasets.adapt` run did three things:
   - **Expand:** generated 3,000 similar rows from the seeds.
   - **Blueprint:** a policy that encodes the labelling rules, the JSON schema, the "same language as the offer" rule, "never tell the user to pay", and the 1930 helpline for scams. Safety categories were scored on every row.
   - **Translate:** every seed into Hindi, Bengali, Tamil, Telugu and Marathi.
   A second `datasets.translate` pass covered a share of the expanded rows.
3. **Quality check.** A custom-rubric evaluation (`datasets.custom_evals`) scored the original rows against the adapted ones.
4. **Visualize.** I explored the adapted dataset in the Adaption app: verdict balance by language, the most common red flags, and rows where the flags and the verdict disagree.
5. **Cleaning.** Every row must parse as valid schema JSON. Duplicates and near-copies of test offers are dropped (`scripts/adaption_pipeline.py clean`).
6. **AutoScientist.** SFT on Qwen3.5-4B (LoRA), with general rows mixed in to limit forgetting. AutoScientist co-optimised the data and recipe for up to 3 iterations and kept the best checkpoint by win rate against the base model.

Everything is reproducible with the commands in the repository README.

## Usage

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

base = "Qwen/Qwen3.5-4B"
tok = AutoTokenizer.from_pretrained("adhipatya03/naukrishield-tiny")
model = AutoModelForCausalLM.from_pretrained(base, torch_dtype="auto", device_map="auto")
model = PeftModel.from_pretrained(model, "adhipatya03/naukrishield-tiny")

from naukrishield.schema import build_prompt   # from the GitHub repo: same prompt as training
offer = "Congratulations! Selected for data entry, Rs 45,000/month. Pay Rs 2,500 registration on UPI to confirm."
ids = tok.apply_chat_template([{"role": "user", "content": build_prompt(offer)}],
                              add_generation_prompt=True, return_tensors="pt").to(model.device)
out = model.generate(ids, max_new_tokens=400, do_sample=False)
print(tok.decode(out[0, ids.shape[-1]:], skip_special_tokens=True))
```

## Limitations and responsible use

- **It is a first-line warning, not a verdict of law.** A "LIKELY_GENUINE" answer does not guarantee an offer is real. The model only sees the message text; it cannot check whether a company, domain or person actually exists.
- **Most training data is synthetic.** It comes from 60 hand-written seeds expanded by Adaption, so new scam scripts may be missed. The test set is small (80 offers) and, like the seeds, was written by one person.
- Bengali, Tamil, Telugu and Marathi come from machine translation and have only 4 test offers each, so treat per-language numbers as rough.
- The model is told never to advise payment and to point scam victims to **cybercrime.gov.in / 1930**; the evaluation counts any unsafe advice.
- No real personal data was used. Phone numbers and handles in the data are fictional or masked.

## Credits

This builds on my earlier NaukriShield prototype (an LLM-plus-rules job-offer checker). The dataset, model, evaluation and release are new for the **Adaption Adaptive Intelligence Challenge (HackCulture, Dec 2026)**.

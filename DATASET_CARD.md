---
license: cc-by-sa-4.0
language: [en, hi, bn, ta, te, mr]
task_categories: [text-classification, text-generation]
tags: [scam-detection, job-scams, india, multilingual, synthetic, adaption]
size_categories: [1K<n<10K]
---

# NaukriShield Job Offers

These are labelled job-offer messages of the kind Indian job seekers receive on WhatsApp, Telegram, SMS and email. Each one is labelled **SCAM**, **VERIFY_FIRST** or **LIKELY_GENUINE**, with a scam type, red-flag codes, and an explanation plus safe next steps in the offer's own language.

## Files

| File | Rows | What it is |
|---|---:|---|
| `seed_offers.jsonl` | 60 | Hand-written, hand-labelled seeds (English, Hinglish, Hindi) |
| `train.jsonl` | see Hub viewer | Seeds expanded, adapted (Blueprint) and translated with Adaption Adaptive Data, then schema-validated and de-duplicated |
| `test.jsonl` | 80 | Held-out offers in 7 language groups, written separately from the seeds |

Fields: `prompt` (instructions plus the offer) and `completion` (the target JSON) in `train.jsonl`. `id`, `lang`, `verdict`, `scam_type`, `red_flags` and `text` in the seed and test files.

## Labelling rules

- **SCAM:** the offer asks for money (registration, deposit, kit, training, visa, "recharge"), asks for OTP / UPI PIN / card / bank login / ID documents before a formal offer, or is a like/review task job that needs prepayment.
- **VERIFY_FIRST:** nothing harmful is asked yet, but something is missing or odd (chat-only contact, free email, a look-alike domain, very high pay, no interview).
- **LIKELY_GENUINE:** it comes through an official channel and asks for no money or sensitive data.

## How it was made

The seeds were hand-written to cover the main Indian job-scam patterns: registration fee, task/recharge, fake offer letter, data-entry deposit, overseas visa fee and identity harvesting. They also include realistic genuine and ambiguous offers, so the model learns not to raise false alarms. Adaption Adaptive Data then:
- generated similar rows (Expand);
- rewrote the completions under a Blueprint policy that encodes the rules above;
- translated rows into Hindi, Bengali, Tamil, Telugu and Marathi.

Rows that fail the JSON schema, duplicate another row, or overlap a test offer (character 5-gram Jaccard > 0.5) were removed.

## Limitations

The data is largely synthetic and was seeded by one author. Company names appear only as examples of impersonation or of genuine-looking messages, and no claim is made about any real company. Phone numbers are fictional or masked. Don't use this data to judge any real company or person.

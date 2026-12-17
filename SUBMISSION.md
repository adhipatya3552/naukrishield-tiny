# HackCulture submission: NaukriShield-Tiny

## Title
NaukriShield-Tiny: an on-device, multilingual job-scam checker for Indian job seekers

## Idea description

**Problem.** Fake job offers are one of the most common online frauds in India. The messages follow a few patterns: a "registration fee" to confirm a seat, a refundable "laptop deposit", like/review "tasks" that later need a prepaid "recharge", or requests for Aadhaar, PAN and OTP before any interview. The people who receive them are usually first-time job seekers reading WhatsApp or Telegram in Hindi, Hinglish or a regional language. Most safety tools are English-only, and the messages are too private to paste into a cloud chatbot.

**What I built.** NaukriShield-Tiny is a LoRA adapter on Qwen3.5-4B that reads one job offer and returns structured JSON:
- a verdict: SCAM, VERIFY_FIRST or LIKELY_GENUINE;
- the scam type;
- red-flag codes from a fixed list of 12, such as advance fee, look-alike domain, OTP request, task-prepay or overseas visa fee;
- an explanation and safe next steps, written in the same language and script as the offer. For scams, the next steps include cybercrime.gov.in and the 1930 helpline.

At 4B parameters it can run on a laptop or phone-class device, so the message never has to leave the user's device.

**How it was built on Adaption, end to end:**
1. **Dataset seeds.** I hand-wrote and labelled 60 job offers in English, Hinglish and Hindi, covering scams, genuine offers and the hard "verify first" middle. The completions are generated from the labels, so every explanation is grounded in the red-flag codes.
2. **Adaptive Data.**
   - **Expand** grew the seeds to 3,000+ rows.
   - **Blueprint** encoded the labelling rules, the JSON schema, "answer in the user's language", "never tell the user to pay" and the 1930 helpline. Safety categories were scored on every row.
   - **Translate** added Hindi, Bengali, Tamil, Telugu and Marathi.
   - A **custom-rubric evaluation** scored the adapted rows at 5.6 out of 10, measured on 99 sampled rows.
3. **Balancing and Visualize.** Checking the first expansion showed it had drifted to 2,500 scam rows against 96 genuine ones, mostly in Hindi script. I fixed it with a second Adaptive Data run on the genuine and verify-first seeds, then stratified sampling and upweighting of genuine offers, for a final 1,715 training rows. Visualize on the final set confirms the balance by script: Latin and Devanagari carry about 400 scam rows each, while Bengali, Tamil and Telugu lean genuine. It also surfaced that "no interview" is the most-cited red flag (797 mentions, ahead of "advance fee" at 641). That is a possible over-flagging tendency, recorded as a limitation.
4. **AutoScientist.** SFT with LoRA on Qwen3.5-4B, using Tiny AutoScientist (under 10B), with 400 general rows mixed in to limit forgetting. Over 3 iterations, the best checkpoint beat the base model in **73.5%** of judged comparisons.
5. **Evaluation.** I wrote a separate held-out set of 80 offers in 7 languages, with near-duplicates filtered out of training. It measures verdict accuracy, macro-F1, false-alarm rate on genuine offers, red-flag F1, valid-JSON rate, same-language rate and unsafe advice.
   - The original NaukriShield rules: 80% accuracy, 10.5% false alarms.
   - A 397B model as a reference ceiling: 92.5%.
   - **Base Qwen3.5-4B → NaukriShield-Tiny: verdict accuracy 82.5% → 93.8%**, macro-F1 0.796 → 0.978, red-flag F1 0.751 → 0.807, answers in the user's own language 96.2% → 100%. That beats the 397B reference on accuracy, with a model about 100x smaller.
   - Zero false alarms on genuine offers and zero unsafe "pay" advice. All 75 complete answers were correct. The 5 misses were Tamil, Telugu and Bengali answers cut off at the 400-token output limit; each had already written the correct SCAM verdict.
6. **Release.** Open weights on Hugging Face and Kaggle, with a model card, a dataset card, a reproducible pipeline script, the evaluation notebook and a Streamlit demo.

**Impact.** It's a private first-line warning in the user's own language, at the moment someone is about to pay a "registration fee". It can be embedded in a WhatsApp bot, a job portal or a phone app without sending the message to any server.

**Honest limits.** Regional-language answers need a larger output budget (the 5 truncations above). The data is mostly synthetic from one author's seeds. The 80-offer test set is small, and the regional-language results rest on 4 offers per language. The model is a warning, not proof that an offer is real.

## Links
- Hugging Face model: https://huggingface.co/adhipatya03/naukrishield-tiny
- Hugging Face dataset: https://huggingface.co/datasets/adhipatya03/naukrishield-job-offers
- Kaggle model: https://www.kaggle.com/models/adhipatyasaxena/naukrishield-tiny
- Kaggle dataset: https://www.kaggle.com/datasets/adhipatyasaxena/naukrishield-job-offers
- GitHub: https://github.com/adhipatya3552/naukrishield-tiny
- LinkedIn post: https://www.linkedin.com/feed/update/urn:li:share:7539282003247116288/

Submitted on HackCulture 17 Dec 2026, 4:26 PM IST (submission ID 6b23bfc1bf11ade0590b7e21).

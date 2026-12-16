"Congratulations, you're selected! Pay ₹999 registration to confirm your seat."
"Send your Aadhaar, PAN and the OTP you just got so HR can open your salary account."

First-time job seekers in India get messages like these every week on WhatsApp, usually in Hindi or Hinglish, and most safety tools reply in English, if at all.

For the Adaptive Intelligence Challenge by Adaption and HackCulture, I'm building NaukriShield-Tiny: a 4B model that tells you in your own language whether a job offer is a scam, which red flags it saw, and what to do next.

The first Adaptive Data expansion of my 60 hand-labelled offers came back with 2,500 scam rows and 96 genuine ones. A model trained on that would call every offer a scam, so I ran a second pass on genuine offers before training Qwen3.5-4B with AutoScientist.

On my 80-offer test set in 7 languages, the tuned 4B model gets 93.8% of verdicts right, up from 82.5% before tuning and just ahead of a 397B model (92.5%). It didn't flag a single genuine offer as a scam.

The open weights are on Hugging Face and Kaggle. Had one of these messages? Send me what it said.

#AdaptiveIntelligenceChallenge #Adaption #HackCulture #JobScams

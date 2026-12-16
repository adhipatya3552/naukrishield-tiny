# NaukriShield-Tiny

A small (<10B) multilingual model that reads a WhatsApp/Telegram/email job offer and replies with JSON: a verdict (SCAM / VERIFY_FIRST / LIKELY_GENUINE), the scam type, red-flag codes, and an explanation plus next steps in the offer's own language. It builds on my earlier NaukriShield project (neathack). The dataset, the model and the evaluation are new for the Adaption Adaptive Intelligence Challenge.

## Runbook
```powershell
pip install -r requirements.txt
$env:ADAPTION_API_KEY="pt_live_..."; $env:PYTHONUTF8="1"
python scripts/build_dataset.py                    # 60 labelled seeds -> prompt/completion rows
python scripts/adaption_pipeline.py models
python scripts/adaption_pipeline.py upload
python scripts/adaption_pipeline.py expand         # estimate; add --go to spend credits
python scripts/adaption_pipeline.py adapt          # Blueprint + translate (hi, bn, ta, te, mr); --go
python scripts/adaption_pipeline.py quality        # custom-rubric score of the adapted data
python scripts/adaption_pipeline.py download
python scripts/adaption_pipeline.py clean          # schema + test-leak filter
python scripts/adaption_pipeline.py upload-clean
python scripts/adaption_pipeline.py train          # AutoScientist, Qwen3.5-4B; --go
python scripts/adaption_pipeline.py status
python scripts/adaption_pipeline.py fetch-model
python eval/evaluate.py --backend rules --name 1-rules-baseline   # base vs tuned: eval/kaggle_eval.ipynb (GPU)
python scripts/publish.py --hf-user NAME --kaggle-user NAME        # dry run; add --go
```
Visualize (in the Adaption app): explore the adapted dataset and screenshot the insights for the submission.

## Files
- `naukrishield/schema.py`: labels, prompt, output checker
- `data/seed/offers.jsonl`: 60 training seeds; `data/test/heldout.jsonl`: 80 held-out offers in 7 languages
- `eval/evaluate.py`: metrics; `results/RESULTS.md`: comparison table

Note: the rules baseline's regex was written alongside the test set, so it is an optimistic baseline.

## Releases
- GitHub: https://github.com/adhipatya3552/naukrishield-tiny
- Hugging Face model: https://huggingface.co/adhipatya03/naukrishield-tiny
- Hugging Face dataset: https://huggingface.co/datasets/adhipatya03/naukrishield-job-offers
- Kaggle model: https://www.kaggle.com/models/adhipatyasaxena/naukrishield-tiny
- Kaggle dataset: https://www.kaggle.com/datasets/adhipatyasaxena/naukrishield-job-offers

# 📄 AI Resume Shortlister

An NLP + machine-learning application that **parses resumes, compares them with a job description and ranks the candidates**, showing *why* each one scored the way they did. It reads **PDF, DOCX and TXT** resumes and turns the unstructured text into structured records (name, contact, skills, years of experience, education).

**Tech:** Python · scikit-learn · TF-IDF · NLP text preprocessing · Streamlit · Plotly

## How it works

```
resume (PDF/DOCX/TXT) ──► text extraction ──► parsing ─┐
                                                       ├──► 9 match features ──► classifier ──► shortlist probability + rank
job description ──────────────────────────► parsing ───┘
```

1. **Text extraction** (`files.py`) - `pypdf` for PDF, `python-docx` for DOCX, plain text otherwise.
2. **Preprocessing** (`preprocess.py`) - lower-casing, URL/e-mail removal, tokenisation, stop-word removal.
3. **Structured parsing** (`parser.py`) - splits the resume into sections and extracts name, e-mail, phone, skills (alias-aware lexicon of ~70 skills), years of experience (explicit statements *and* date ranges, overlaps merged) and highest education level.
4. **Feature engineering** (`matcher.py`) - for each resume/job pair: TF-IDF cosine similarity, skill coverage, skill Jaccard overlap, matched/total skill counts, experience gap/flag, education gap/flag.
5. **Ranking** - a Random Forest turns the features into a shortlist probability. With no trained model, a transparent weighted formula is used instead.

## Project structure

```
ai-resume-shortlister/
├── app.py                         # Streamlit interface
├── resume_shortlister/
│   ├── files.py                   # PDF / DOCX / TXT reading
│   ├── preprocess.py              # text cleaning + tokenisation
│   ├── skills.py                  # skill lexicon + extraction
│   ├── parser.py                  # resume + job description parsing
│   ├── matcher.py                 # features, scoring, ranking
│   ├── train.py                   # train + evaluate the classifier
│   └── synthetic.py               # synthetic data generator
├── samples/                       # demo job description + 9 resumes
├── tests/
└── requirements.txt
```

## Quick start

```bash
git clone https://github.com/<your-username>/ai-resume-shortlister.git
cd ai-resume-shortlister
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 1. generate demo training data (2,000 labelled resume/job pairs)
python -m resume_shortlister.synthetic --n_pairs 2000 --out data/pairs.csv

# 2. train the model
python -m resume_shortlister.train --data data/pairs.csv --out models/shortlister.joblib

# 3. launch the app
streamlit run app.py
```

In the app, paste or upload a job description, upload resumes (or tick *include the bundled sample resumes*) and click **Rank candidates**. You get a ranked chart, a table with matched/missing skills, per-candidate explanations, and CSV/JSON downloads. The model step is optional - without it the app uses the rule-based score.

### Use your own data

Train on real labelled data with a CSV that has the columns `resume_text`, `job_description`, `label` (1 = shortlisted, 0 = rejected):

```bash
python -m resume_shortlister.train --data my_labelled_pairs.csv
```

Use the library directly:

```python
from resume_shortlister import Shortlister, extract_text, parse_resume

shortlister = Shortlister.load("models/shortlister.joblib")
resumes = [parse_resume(extract_text(p)) for p in ["a.pdf", "b.docx"]]
print(shortlister.rank(open("job.txt").read(), resumes, labels=["a", "b"]))
```

## Output

Running `streamlit run app.py` on the bundled sample job description (Data Scientist) and 9 sample resumes:

**1. Input** - paste or upload a job description, add resumes, click *Rank candidates*

![Input screen](screenshots/1_input.png)

**2. Ranked result** - score chart (blue = shortlisted), table with matched skills, and an explanation per candidate

![Ranking result](screenshots/2_ranking.png)

The same output as files is in [`results/`](results):

| File | Content |
|---|---|
| [`sample_ranking.csv`](results/sample_ranking.csv) | the ranking table shown above |
| [`sample_structured_resumes.json`](results/sample_structured_resumes.json) | structured data (name, e-mail, skills, experience, education) parsed from each resume |
| [`training_metrics.json`](results/training_metrics.json) | accuracy, precision, recall, F1, ROC-AUC and feature importances from training |

## Results - and what they do and don't mean

The demo data is **synthetic**: resumes and job descriptions are generated, and the shortlist label comes from a hidden rule (skill coverage + experience + education + random noise). The numbers below therefore show that the pipeline works end to end; **they are not evidence of real-world hiring accuracy.** Measured with the commands above (seed 42):

| Check | Result |
|---|---|
| Shortlist classifier, held-out test accuracy (400 pairs) | 90.0% |
| &nbsp;&nbsp;precision / recall / F1 | 0.83 / 0.82 / 0.82 |
| &nbsp;&nbsp;ROC-AUC | 0.97 |
| &nbsp;&nbsp;baselines: rule-based formula / always "reject" | 80.0% / 71.5% |
| Parsing vs. ground truth on 1,000 synthetic resumes | skills F1 0.99, experience (±1 yr) 100%, education 100%, e-mail 100% |

The synthetic resumes follow common, well-structured layouts, so parsing accuracy on messy real-world PDFs (multi-column layouts, scanned images, creative templates) will be lower. To get meaningful numbers, evaluate on your own labelled resumes.

## Tests

```bash
pytest
```

Covers skill matching (aliases, word boundaries), parsing accuracy against ground truth, PDF/DOCX/TXT reading, ranking order, model training and save/load.

## Limitations

* Rule-based parsing works best on text-based resumes with standard section headings; scanned (image-only) PDFs need OCR first.
* The skill lexicon is a starter set - extend `SKILL_ALIASES` in `skills.py` for your domain.
* The parser cannot tell "required" from "nice to have" skills in a job description; all detected skills count as required.
* Automated screening can encode bias. Use the ranking to support - not replace - human review, and audit it on your own data.

## License

MIT - see [LICENSE](LICENSE).

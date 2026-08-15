# ATS Scorer Build Plan

**Created:** June 12, 2026
**Status:** ✅ Built and tested
**Research:** `docs/ats-scorer-research.md`
**Script:** `scripts/ats-score.py`
**Config:** `scripts/ats-score-config.json`

## Architecture

```
scripts/ats-score.py --pdf <resume.pdf> --jd <job_description.txt>
```

Output: JSON with score breakdown + human-readable report.

### Dependencies (already in Hermes venv)
- `sklearn` — TF-IDF keyword extraction
- `nltk` — tokenization, stopwords, stemming
- `pdftotext` (CLI) — PDF text extraction
- `pdfminer` — fallback PDF parsing

### Phase 1: Keyword Score (50% weight)

1. Extract text from PDF via `pdftotext`
2. Parse JD text, extract top 20 keywords using TF-IDF (sklearn)
3. For each keyword, check resume:
   - Exact match (case-insensitive): 100% points
   - Stemmed match (Porter stemmer): 75% points
   - Synonym match (curated ML/AI synonym map): 50% points
4. Weight by section:
   - Summary: ×3
   - Skills: ×2
   - Experience bullets: ×1
5. Score = (weighted matched / total weighted) × 100
6. Output: score + matched list + missing list + patch suggestions

### Phase 2: Format Compliance (pass/fail gate)

1. PDF is text-based (not scanned image) — check if pdftotext output > 100 chars
2. Standard section headers present — regex for Summary/Experience/Education/Skills
3. Contact info present — email regex, phone regex, LinkedIn URL
4. Single-column heuristic — check no side-by-side text blocks
5. Output: PASS or FAIL with specific reasons

### Phase 3: Content Quality (25% weight)

1. Action verbs — check each bullet starts with action verb (curated list of 200+)
2. Quantifiable results — regex for numbers, %, $, timeframes in bullets
3. Bullet length — count words per bullet, flag >30 words
4. Tense consistency — past tense for past roles, present for current role
5. Output: score 0-100 per check

### Phase 4: Section Completeness (25% weight)

1. Professional summary present (3-4 sentences)
2. Skills section with 5-15 relevant skills
3. Education: degree + school + dates
4. Each job: company + title + dates + 3-5 bullets
5. Output: checklist with weights

### Overall Score Calculation

```
if format_check FAILED:
    overall = 0 (hard fail)
else:
    overall = keyword_score * 0.50 + content_quality * 0.25 + completeness * 0.25
```

### Output Format

```
ATS Score: 87/100
├── Format: ✅ PASS
├── Keywords: 82/100 (18/20 matched)
│   ├── ✅ PyTorch, LangChain, RAG, LLM, Python, Docker, Kubernetes, ...
│   └── ❌ MISSING: RLHF, distributed training
├── Content: 78/100
│   ├── Action verbs: 12/15
│   ├── Metrics: 6/15 bullets
│   └── Bullet length: All good
└── Completeness: 95/100
    ├── Summary: ✅ | Skills: ✅ | Education: ✅ | Experience: ✅
```

### Phase 5: Pipeline Integration

- Auto-run `ats-score.py` after every `generate-pdf.mjs`
- Save score to report JSON alongside the PDF
- If score < 80, surface missing keywords for patching
- Daily cron includes score in Telegram delivery

### Key Files to Create

- `scripts/ats-score.py` — main scorer
- `scripts/ats-score-config.json` — synonym maps, action verb lists, section weights
- `scripts/synonyms.py` — ML/AI skill synonym database

### Borrowing from Resume-Matcher (27.3K ⭐ GitHub)

- Word-boundary regex for keyword matching: `(?<!\w)keyword(?!\w)`
- Skill normalization: lowercase, collapse whitespace
- Multi-pass concept: keyword injection → buzzword cleanup → alignment check
- Their approach uses LLMs; ours uses deterministic TF-IDF + regex (no API needed)

### Reference: Open Source Projects

- Resume-Matcher (27.3K ⭐) — LLM-based resume tailoring, keyword matching
- OpenResume (8.7K ⭐) — ATS parser algorithm documentation
- pyresparser (961 ⭐) — NLP resume parser
- ResumeWorded scoring categories: Impact, Brevity, Style, Skills

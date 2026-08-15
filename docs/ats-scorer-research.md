# ATS Scorer Research — June 12, 2026

## How ATS Systems Actually Parse Resumes

### The 4-Stage Parsing Pipeline (confirmed by OpenResume, Textkernel, Sovren)

**Stage 1: File Decoding & Text Extraction**
- PDF: Uses pdf.js to decode ISO 32000 spec. Extracts text items with X/Y position, font metadata, newline flags
- DOCX: XML parsing (python-docx, mammoth.js, Apache Tika)
- HTML: DOM parsing (BeautifulSoup, Cheerio)
- Scanned PDFs: OCR (Tesseract, ABBYY) — 30-60% accuracy vs 95%+ for text PDFs

**Stage 2: Text Consolidation & Line Grouping**
- Adjacent text items merged by X-distance < average char width
- Grouped into lines by Y-coordinate proximity
- Fixes PDFs splitting phone numbers into 3+ items

**Stage 3: Section Detection**
- Primary: Bold + ALL CAPS + only item on line → section title
- Fallback: Keyword match against known headers ("Education", "Experience", "Skills", "Summary")
- **Two-column layouts catastrophically fail** — parser interleaves sidebar with main content ("column bleed")

**Stage 4: Field Extraction (Regex + NLP)**
- Contact: email/phone/location via regex
- Name: first bold text or NER
- Education: degree keywords + university database matching
- Experience: company + title + date range regex
- Skills: matched against 50,000+ skill taxonomy databases

### Major ATS Parser Backends

| ATS | Parser | Notes |
|-----|--------|-------|
| Textkernel/Sovren | Powers 60%+ of global HR tech, 2B+ resumes/year | AI/ML + rule-based hybrid |
| Greenhouse | Third-party (likely Textkernel) | Better-than-average accuracy |
| Workday | Proprietary "Disa" | Strict on format, penalizes non-standard layouts |
| Taleo (Oracle) | Older engine (Affinda?) | Poor on modern formats, low parse rate |
| iCIMS | Textkernel backend | Good multilingual support |
| Lever | Textkernel-based | Better handling of modern designs |
| BambooHR | Simpler engine | More parsing failures on complex formats |
| AshbyHQ | Custom stack | Modern, likely OCR + NLP combo |

### Parse Rate by File Format

1. Plain text (.txt) — 100%
2. DOCX — 95%+
3. Text-based PDF — 90-95% (if single-column)
4. HTML — 85-90%
5. Scanned PDF/image — 30-60%
6. Image-heavy PDF — 20-40%

### Why Resumes Get Rejected by ATS

1. **Column bleed** — two-column layouts cause sidebar text to merge with main content
2. **Icons replacing labels** — ✉️ 📱 instead of "Email:" "Phone:" = null contact fields
3. **Tables** — parsed as data grids, destroys reading order
4. **Non-standard headers** — "Where I've Been" instead of "Experience" fails fallback match
5. **Date format confusion** — mixing "Jan 2020", "01/2020", "2020.01"
6. **Embedded objects** — text rendered as vector paths (Canva exports)
7. **Font encoding** — custom fonts → garbled Unicode
8. **Headers/footers** — page numbers mixed into content

### Keyword Matching Mechanisms

1. **Exact match** — case-insensitive string comparison ("Python" = "python" ≠ "Python3")
2. **Stemming** — "Managing" → "manage", "Managed" → "manage" (Porter/Snowball)
3. **Synonym expansion** — "JavaScript" ↔ "JS", "Machine Learning" ↔ "ML" (skill ontologies)
4. **Fuzzy/semantic** — BERT/Sentence-BERT embeddings, cosine similarity (modern ATS like Textkernel)
5. **TF-IDF scoring** — rare keywords in JD get higher weight when matched in resume

### Candidate Ranking Formula

```
Score = (w1 × keyword_match_pct) + (w2 × experience_relevance) + 
        (w3 × education_match) + (w4 × skills_overlap) + (w5 × recency)
```

**Auto-reject threshold**: Below 60-70% keyword match = deprioritized or rejected

---

## Commercial ATS Scoring Services

### Jobscan
- Primary metric: **Resume-to-JD match percentage**
- Checks: hard skills, soft skills, job title match, education, location, experience level, quantifiable results
- Recommended minimum: **80% match**
- Uses NLP (likely TF-IDF) for keyword extraction
- Synonym matching included

### ResumeWorded
- Scores on **4 categories (0-100 each)**:
  - **Impact** (53/100 typical): action verbs, quantifiable results, achievement-oriented
  - **Brevity** (80/100): bullet length, filler words, overall length
  - **Style** (49/100): missing sections, inconsistencies, grammar
  - **Skills** (100/100): hard skills present, keywords relevant, 5-10 recommended (15+ = red flag)
- Line-by-line bullet analysis
- Analyzed 1M+ job posts for keyword database
- Recommended minimum: **80%**

### Section Weighting (cross-service consensus)
- Experience: 40-50%
- Skills: 20-25%
- Summary: 10-15%
- Education: 10-15%
- Other: 5-10%

### Hard Rules (cause rejection)
- Must be PDF or DOCX
- Standard section headers
- No tables, columns, text boxes
- No images/graphics replacing text
- Contact info in plain text (not headers/footers)
- File size under 2-5MB

### Soft Rules (improve score)
- Mirror exact JD keywords
- Use both acronym + full form (ML + Machine Learning)
- 5-10 relevant hard skills
- Start bullets with action verbs
- Include quantifiable achievements
- 1-2 line bullets
- Past tense for past positions
- 1-2 pages max
- Include professional summary

---

## Open Source Reference Implementations

1. **Resume-Matcher** (27.4K ⭐) — Python, uses TF-IDF + BERT embeddings + cosine similarity + Qdrant vector search
2. **OpenResume** (8.7K ⭐) — TypeScript, pdf.js-based parser, most detailed algorithm documentation
3. **pyresparser** (961 ⭐) — Python NLP parser using NLTK + spaCy, regex contact extraction, NER for names/orgs

---

## Design Spec for Our ATS Scorer

Based on research, our scorer should check:

### 1. Format Compliance (pass/fail)
- [ ] PDF is text-based (selectable text, not scanned image)
- [ ] Single-column layout (no sidebars, no columns)
- [ ] No tables or text boxes
- [ ] Standard section headers present (Summary, Experience, Education, Skills)
- [ ] Contact info in plain text at top
- [ ] File size < 5MB

### 2. Keyword Match Score (0-100)
- Extract top 20 keywords from JD using TF-IDF
- Check each keyword in resume text:
  - Exact match: full points
  - Stemmed match (Porter stemmer): 75% points
  - Synonym match (curated map): 50% points
- Weight by section: Summary ×3, Skills ×2, Experience bullets ×1
- Score = (weighted matched keywords / total weighted keywords) × 100

### 3. Content Quality Score (0-100)
- Action verbs at start of bullets (checked against action verb list)
- Quantifiable results (regex for numbers, %, $, timeframes)
- Bullet length (1-2 lines optimal, >3 lines penalized)
- Tense consistency (past for past roles, present for current)
- No passive voice at bullet starts

### 4. Section Completeness (0-100)
- Professional summary present (3-4 lines)
- Skills section with 5-10 relevant skills
- Education with degree + school + dates
- Each job has: company, title, dates, 3-5 bullets
- Publications (bonus, not required)

### Overall Score = Format (pass/fail gate) + weighted(Keyword 50%, Content 25%, Completeness 25%)

### Output Format
```
ATS Score: 87/100
├── Format: ✅ PASS (text PDF, single-column, standard headers)
├── Keywords: 82/100 (18/20 JD keywords matched)
│   ├── ✅ Matched: PyTorch, LangChain, RAG, LLM, Python, Docker, Kubernetes...
│   └── ❌ Missing: RLHF, distributed training
├── Content: 78/100
│   ├── Action verbs: 12/15 bullets start with action verbs
│   ├── Metrics: 6 bullets have quantifiable results
│   └── Bullet length: All within 1-2 lines
└── Completeness: 95/100
    ├── Summary: ✅ Present (3 lines)
    ├── Skills: ✅ 8 relevant skills
    ├── Education: ✅ MS + BS with dates
    └── Experience: ✅ 3 roles with company/title/dates/bullets
```

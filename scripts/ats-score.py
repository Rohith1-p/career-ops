#!/usr/bin/env python3
"""
ATS Scorer — Local resume-to-JD scoring tool.
Scores resume PDF against job description on 4 dimensions:
  1. Format Compliance (pass/fail gate)
  2. Keyword Match (50% weight)
  3. Content Quality (25% weight)
  4. Section Completeness (25% weight)

Usage:
  python3 ats-score.py --pdf <resume.pdf> --jd <job_description.txt>
  python3 ats-score.py --pdf <resume.pdf> --jd-text "Job description string..."
"""

import argparse
import json
import os
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import TfidfVectorizer

# ── Config ────────────────────────────────────────────────────────────────

SCRIPT_DIR = Path(__file__).parent
CONFIG_PATH = SCRIPT_DIR / "ats-score-config.json"

with open(CONFIG_PATH) as f:
    CONFIG = json.load(f)

SYNONYM_MAP = CONFIG["synonym_map"]
ACTION_VERBS = set(CONFIG["action_verbs"])
SECTION_HEADERS = CONFIG["section_headers"]

# Build reverse synonym lookup: "js" → "javascript", "ml" → "machine learning"
REVERSE_SYNONYMS = {}
for canonical, variants in SYNONYM_MAP.items():
    REVERSE_SYNONYMS[canonical.lower()] = canonical.lower()
    for v in variants:
        REVERSE_SYNONYMS[v.lower()] = canonical.lower()

stemmer = PorterStemmer()
STOP_WORDS = set(stopwords.words("english"))

# ── PDF Text Extraction ──────────────────────────────────────────────────

def extract_text_from_pdf(pdf_path: str) -> str:
    """Extract text from PDF using pdftotext CLI, fallback to pdfminer."""
    try:
        result = subprocess.run(
            ["pdftotext", "-layout", pdf_path, "-"],
            capture_output=True, text=True, timeout=10
        )
        text = result.stdout.strip()
        if len(text) > 100:
            return text
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass

    # Fallback to pdfminer
    try:
        from pdfminer.high_level import extract_text as pm_extract
        text = pm_extract(pdf_path).strip()
        if len(text) > 100:
            return text
    except Exception:
        pass

    return ""


# ── Section Parsing ──────────────────────────────────────────────────────

def parse_sections(text: str) -> dict[str, str]:
    """Split resume text into sections based on header detection.
    Headers must be short (< 60 chars), on their own line, and match known section names.
    """
    lines = text.split("\n")
    sections = {}
    current_section = "_header"
    current_lines = []

    for line in lines:
        stripped = line.strip()
        if not stripped:
            if current_lines:
                current_lines.append("")
            continue

        # Check if this line is a section header
        # Must be short (< 60 chars) to avoid matching sentences containing "experience"
        header_match = None
        if len(stripped) < 60:
            line_lower = stripped.lower().rstrip(":")
            for section_key, variants in SECTION_HEADERS.items():
                for variant in variants:
                    if line_lower == variant:
                        header_match = section_key
                        break
                if header_match:
                    break

        if header_match:
            # Save previous section
            if current_lines:
                sections[current_section] = "\n".join(current_lines).strip()
            current_section = header_match
            current_lines = []
        else:
            current_lines.append(stripped)

    # Save last section
    if current_lines:
        sections[current_section] = "\n".join(current_lines).strip()

    return sections


# ── Phase 1: Keyword Score (50%) ─────────────────────────────────────────

# Generic filler words that TF-IDF may overvalue in short JDs
GENERIC_TERMS = {
    "experience", "strong", "understanding", "familiarity", "knowledge",
    "ability", "skills", "work", "team", "preferred", "required",
    "nice", "have", "plus", "years", "looking", "join", "role",
    "related", "field", "including", "techniques", "using",
}

def extract_jd_keywords(jd_text: str, top_n: int = 20) -> list[tuple[str, float]]:
    """Extract top N meaningful keywords from JD using TF + filtering.
    
    Single-document TF-IDF is degenerate (all terms get same IDF), so we use
    term frequency with aggressive filtering for generic/filler words.
    Multi-word terms get a boost since they're more specific.
    """
    from collections import Counter
    
    # Preprocess — keep hyphens within words, split on sentence/phrase boundaries
    cleaned = jd_text.lower()
    # Remove punctuation except hyphens between word chars
    cleaned = re.sub(r"(?<!\w)[^\w\s\-]|(?!\w)[^\w\s\-]", " ", cleaned)
    # Split into chunks by sentence boundaries AND commas (comma-separated skill lists shouldn't chain)
    phrases = re.split(r"[\.\n\:\;\,]+", cleaned)
    
    freq = Counter()

    for phrase in phrases:
        words = phrase.split()
        words = [w for w in words if w not in STOP_WORDS and len(w) >= 2 and w not in GENERIC_TERMS]
        
        # Skip very long phrases (prose paragraphs generate noise n-grams)
        # Only extract 1-grams from long phrases, n-grams from short ones
        if len(words) < 1:
            continue

        # Always extract 1-grams
        for w in words:
            if len(w) >= 3 and w not in GENERIC_TERMS:
                freq[w] += 1

        # Only extract n-grams from phrases with ≤ 8 meaningful words
        if len(words) <= 8:
            for i in range(len(words) - 1):
                w1, w2 = words[i], words[i+1]
                if w1 not in GENERIC_TERMS or w2 not in GENERIC_TERMS:
                    freq[f"{w1} {w2}"] += 1

            for i in range(len(words) - 2):
                w1, w2, w3 = words[i], words[i+1], words[i+2]
                if not all(w in GENERIC_TERMS for w in [w1, w2, w3]):
                    freq[f"{w1} {w2} {w3}"] += 1

    # Score: frequency × length_boost × specificity_penalty
    scored = []
    for term, count in freq.items():
        term_words = term.split()
        length_boost = 1.0 + 0.3 * (len(term_words) - 1)
        generic_count = sum(1 for w in term_words if w in GENERIC_TERMS)
        generic_penalty = 1.0 - 0.3 * generic_count
        if len(term_words) == 1 and len(term_words[0]) <= 4:
            generic_penalty *= 0.5
        score = count * length_boost * max(0.1, generic_penalty)
        scored.append((term, score))

    scored.sort(key=lambda x: x[1], reverse=True)

    # Deduplicate: prefer longer, more specific terms over their sub-terms
    deduped = []
    for term, score in scored:
        term_words = term.split()
        # Check if this term is redundant with already selected terms
        is_dup = False
        for seen in list(deduped):
            seen_words = seen[0].split()
            # If both are 2+ words and share all but one word, keep the higher-scored
            if len(term_words) == len(seen_words) and len(term_words) >= 2:
                overlap = sum(1 for w in term_words if w in seen_words)
                if overlap >= len(term_words) - 1:
                    is_dup = True
                    break
        if not is_dup:
            deduped.append((term, score))
        if len(deduped) >= top_n:
            break

    return deduped


def match_keyword(keyword: str, resume_text: str, resume_lower: str) -> tuple[str, float, str]:
    """
    Match a JD keyword against resume text.
    Returns (keyword, score_0_to_1, match_type).
    """
    kw_lower = keyword.lower()
    kw_words = kw_lower.split()

    # For multi-word keywords, check if the full phrase exists
    # 1. Exact full-phrase match (word boundary)
    if len(kw_words) >= 2:
        pattern = rf"(?<!\w){re.escape(kw_lower)}(?!\\w)"
        if re.search(pattern, resume_lower):
            return (keyword, 1.0, "exact")

    # For single-word keywords
    if len(kw_words) == 1:
        pattern = rf"(?<!\w){re.escape(kw_lower)}(?!\\w)"
        if re.search(pattern, resume_lower):
            return (keyword, 1.0, "exact")

    # 2. Stemmed match — check each component word
    kw_stems = [stemmer.stem(w) for w in kw_words]
    resume_words = resume_lower.split()
    resume_stems = [stemmer.stem(w) for w in resume_words]

    # For multi-word: check if all stems appear within a window
    if len(kw_stems) >= 2:
        all_stems_found = all(s in resume_stems for s in kw_stems)
        if all_stems_found:
            # Check proximity (within 5 words of each other)
            for i, ws in enumerate(resume_stems):
                if ws == kw_stems[0]:
                    window_size = len(kw_stems) + 4
                    window = resume_stems[i:i + window_size]
                    if all(s in window for s in kw_stems):
                        return (keyword, 0.75, "stemmed")
            # Stems exist but not in proximity — partial match
            matched_stems = sum(1 for s in kw_stems if s in resume_stems)
            partial_score = matched_stems / len(kw_stems)
            if partial_score >= 0.5:
                return (keyword, partial_score * 0.75, "partial-stemmed")
    else:
        # Single word stemmed match
        if kw_stems[0] in resume_stems:
            return (keyword, 0.75, "stemmed")

    # 3. Synonym match — check individual words against synonym map
    synonym_matches = 0
    best_synonym = ""
    for w in kw_words:
        canonical = REVERSE_SYNONYMS.get(w)
        if canonical:
            all_forms = [canonical] + SYNONYM_MAP.get(canonical, [])
            for form in all_forms:
                pattern = rf"(?<!\w){re.escape(form)}(?!\\w)"
                if re.search(pattern, resume_lower):
                    synonym_matches += 1
                    best_synonym = form
                    break

    if synonym_matches > 0:
        if len(kw_words) == 1:
            return (keyword, 0.5, f"synonym→{best_synonym}")
        # Multi-word: proportion matched
        ratio = synonym_matches / len(kw_words)
        if ratio >= 0.5:
            return (keyword, ratio * 0.5, f"partial-synonym({synonym_matches}/{len(kw_words)})")

    # 4. Check if any resume word is a synonym of any keyword word
    for resume_word in set(resume_lower.split()):
        rw_canonical = REVERSE_SYNONYMS.get(resume_word)
        if rw_canonical:
            for kw in kw_words:
                kw_canonical = REVERSE_SYNONYMS.get(kw)
                if kw_canonical and rw_canonical == kw_canonical:
                    if len(kw_words) == 1:
                        return (keyword, 0.5, "synonym")
                    # Partial synonym match for multi-word
                    return (keyword, 0.3, f"partial-synonym")

    return (keyword, 0.0, "miss")


def score_keywords(jd_keywords: list, resume_text: str, sections: dict) -> dict:
    """Score keyword match with section weighting."""
    resume_lower = resume_text.lower()

    results = {
        "score": 0,
        "matched": [],
        "missing": [],
        "details": [],
    }

    # Section weights for context-aware scoring
    section_weights = {
        "summary": 3.0,
        "skills": 2.0,
        "experience": 1.0,
        "education": 0.5,
    }

    total_weight = 0.0
    weighted_score = 0.0

    for keyword, tfidf_score in jd_keywords:
        kw_lower = keyword.lower()
        match_result = match_keyword(keyword, resume_text, resume_lower)
        _, base_score, match_type = match_result

        # Determine which section this keyword appears in (for bonus context)
        best_section = None
        best_section_weight = 0.0
        for section_key, section_text in sections.items():
            if section_key in section_weights:
                section_lower = section_text.lower()
                if re.search(rf"(?<!\w){re.escape(kw_lower)}(?!\\w)", section_lower):
                    sw = section_weights.get(section_key, 1.0)
                    if sw > best_section_weight:
                        best_section = section_key
                        best_section_weight = sw

        # Weight: tfidf importance × section weight (if found in a key section)
        effective_weight = tfidf_score
        if best_section and base_score > 0:
            effective_weight *= best_section_weight

        total_weight += tfidf_score
        weighted_score += base_score * effective_weight

        detail = {
            "keyword": keyword,
            "score": base_score,
            "match_type": match_type,
            "section": best_section,
        }
        results["details"].append(detail)

        if base_score > 0:
            results["matched"].append((keyword, match_type, best_section))
        else:
            results["missing"].append(keyword)

    if total_weight > 0:
        results["score"] = min(100, round((weighted_score / total_weight) * 100, 1))
    else:
        results["score"] = 0

    return results


# ── Phase 2: Format Compliance (pass/fail) ───────────────────────────────

def check_format_compliance(pdf_path: str, resume_text: str, sections: dict) -> dict:
    """Check format compliance — ATS gate check."""
    checks = {
        "text_based_pdf": False,
        "standard_headers": False,
        "contact_info": False,
        "single_column": False,
        "passed": False,
        "issues": [],
    }

    # 1. Text-based PDF
    if len(resume_text) > 100:
        checks["text_based_pdf"] = True
    else:
        checks["issues"].append("PDF may be scanned/image-based — pdftotext extracted <100 chars")

    # 2. Standard section headers
    found_headers = set()
    for section_key in ["summary", "experience", "education", "skills"]:
        if section_key in sections:
            found_headers.add(section_key)
    required = {"experience", "education"}
    if found_headers >= required:
        checks["standard_headers"] = True
    else:
        missing = required - found_headers
        checks["issues"].append(f"Missing standard headers: {', '.join(missing)}")

    # 3. Contact info
    has_email = bool(re.search(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}", resume_text))
    has_phone = bool(re.search(r"(\+1[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}", resume_text))
    has_linkedin = bool(re.search(r"linkedin\.com/in/", resume_text, re.IGNORECASE))
    if has_email and has_phone:
        checks["contact_info"] = True
    else:
        issues = []
        if not has_email:
            issues.append("no email")
        if not has_phone:
            issues.append("no phone")
        checks["issues"].append(f"Contact info incomplete: {', '.join(issues)}")

    # 4. Single-column heuristic
    # pdftotext -layout preserves spacing; check for wide gaps indicating columns
    try:
        result = subprocess.run(
            ["pdftotext", "-layout", pdf_path, "-"],
            capture_output=True, text=True, timeout=10
        )
        layout_text = result.stdout
        lines = layout_text.split("\n")
        multi_column_lines = 0
        for line in lines:
            if len(line) > 20:
                # Count large gaps (>6 consecutive spaces) mid-line
                gaps = re.findall(r" {6,}", line)
                if gaps:
                    multi_column_lines += 1
        # If >30% of content lines have multi-column indicators
        total_content_lines = sum(1 for l in lines if len(l.strip()) > 20)
        if total_content_lines > 0 and multi_column_lines / total_content_lines > 0.3:
            checks["issues"].append(
                f"Possible multi-column layout ({multi_column_lines}/{total_content_lines} lines have column-like gaps)"
            )
        else:
            checks["single_column"] = True
    except Exception:
        # Can't check, assume OK
        checks["single_column"] = True

    # Overall pass
    critical_checks = ["text_based_pdf", "standard_headers", "contact_info"]
    checks["passed"] = all(checks[c] for c in critical_checks)
    if not checks["passed"]:
        checks["issues"].insert(0, "FORMAT CHECK FAILED — resume may not parse correctly in ATS")

    return checks


# ── Phase 3: Content Quality (25%) ───────────────────────────────────────

def extract_bullets(text: str) -> list[str]:
    """Extract bullet points from resume text.
    Handles: explicit bullets (• - * → ►), indented paragraphs (layout mode),
    and bare action-verb lines (non-layout PDFs common in our pipeline).
    """
    bullets = []
    lines = text.split("\n")

    # Pass 1: Merge continuation lines into blocks
    # Strategy: accumulate text, start new block when we see an action verb after
    # non-empty content (handles both blank-line and no-blank-line PDFs)
    blocks = []
    current_block = ""

    for line in lines:
        stripped = line.strip()
        if not stripped:
            if current_block:
                blocks.append(current_block.strip())
                current_block = ""
            continue

        # Check if this line starts a new block
        starts_new_block = False

        # 1. Explicit bullet characters
        if re.match(r"^[\•\-\*\→\►\●\○\◾\▸]\s+", stripped):
            starts_new_block = True
            stripped = re.sub(r"^[\•\-\*\→\►\●\○\◾\▸]\s+", "", stripped)
        # 2. Numbered list
        elif re.match(r"^\d+[\.\)]\s+", stripped):
            starts_new_block = True
            stripped = re.sub(r"^\d+[\.\)]\s+", "", stripped)
        # 3. Indented line (layout mode)
        elif len(line) > 0 and line[0] == ' ' and len(stripped) > 15:
            starts_new_block = True
        # 4. Line starts with action verb and there's already content in current block
        #    This handles no-blank-line PDFs where bullets run together
        elif current_block and len(stripped) > 15:
            first_word = stripped.split()[0].lower().rstrip(",.;:")
            if first_word in ACTION_VERBS:
                starts_new_block = True

        if starts_new_block:
            if current_block:
                blocks.append(current_block.strip())
            current_block = stripped
        elif current_block:
            # Continuation line — merge
            current_block += " " + stripped
        else:
            # First content line (might be company name, title, etc.)
            # Just start a block — we'll filter non-bullets later
            current_block = stripped

    if current_block:
        blocks.append(current_block.strip())

    # Pass 2: Filter blocks to actual bullets
    # Skip short lines, section headers, metadata, company names, dates, job titles
    SECTION_HEADERS = {
        "professional", "work", "experience", "education", "publications",
        "technical", "skills", "projects", "summary", "employment",
    }
    SKIP_WORDS = {
        "tech:", "languages:", "gpa:", "ml/ai:", "mlops", "languages",
        "agentic", "llm", "cloud", "data", "deployment", "optimization",
        "model", "inference", "recommendation", "research", "full-stack", "fullstack",
    }
    for block in blocks:
        if len(block) < 20:
            continue
        # Skip ALL-CAPS section headers
        if block.isupper() and len(block) < 50:
            continue
        first_word = block.split()[0].lower().rstrip(",.;:")
        # Skip known section headers
        if first_word in SECTION_HEADERS:
            continue
        # Skip known non-bullet patterns
        if first_word in SKIP_WORDS:
            continue
        # Skip things that look like dates
        if re.match(r"^(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec|sept)\s+\d", first_word):
            continue
        # Skip name / contact info blocks
        if re.match(r"^[a-z]+\s+\d+", block.lower()):  # like "rohith +1"
            continue
        # Skip skill entries (contain category: like "Languages: Python...")
        if re.search(r"^\w[\w\s/&]*:\s+\w", block) and block.count(":") >= 1 and len(block.split(":")[0]) < 30:
            continue
        # Skip education entries (contain degree info)
        if "m.s." in block.lower() or "b.e." in block.lower() or "b.tech" in block.lower() or "gpa:" in block.lower():
            continue
        # Skip publication entries (contain italic/arxiv markers or "perumandla")
        if "arxiv" in block.lower() or "perumandla" in block.lower() or "thesis" in block.lower():
            continue
        bullets.append(block)

    return bullets


def score_content_quality(resume_text: str, sections: dict) -> dict:
    """Score content quality: action verbs, metrics, bullet length."""
    bullets = extract_bullets(resume_text)
    if not bullets:
        # Try extracting from experience section directly
        exp_text = sections.get("experience", "")
        bullets = extract_bullets(exp_text)

    results = {
        "score": 0,
        "total_bullets": len(bullets),
        "action_verbs": {"count": 0, "total": 0, "details": []},
        "quantifiable": {"count": 0, "details": []},
        "bullet_length": {"ok": 0, "long": 0, "details": []},
        "passive_voice": {"count": 0, "details": []},
    }

    if not bullets:
        results["score"] = 0
        return results

    action_count = 0
    metric_count = 0
    length_ok = 0
    passive_count = 0

    for bullet in bullets:
        first_word = bullet.split()[0].lower().rstrip(",.;:")
        results["action_verbs"]["total"] += 1

        # Action verb check
        if first_word in ACTION_VERBS:
            action_count += 1
        else:
            results["action_verbs"]["details"].append(
                f"Missing action verb: '{first_word}...' → use: {', '.join(list(ACTION_VERBS)[:5])}"
            )

        # Quantifiable results
        has_metric = bool(re.search(
            r"\d+%|\$[\d,]+|[\d,]+\+?|\d+\s*(users|customers|clients|projects|models|teams|people|applications|reduction|increase|improvement|accuracy|f1|score|revenue|cost|time|hours|days|weeks|months)",
            bullet, re.IGNORECASE
        ))
        if has_metric:
            metric_count += 1
        else:
            results["quantifiable"]["details"].append(
                f"No metrics: '{bullet[:60]}...'" if len(bullet) > 60 else f"No metrics: '{bullet}'"
            )

        # Bullet length (target: 10-30 words)
        word_count = len(bullet.split())
        if 10 <= word_count <= 30:
            length_ok += 1
        else:
            status = "too short" if word_count < 10 else f"too long ({word_count} words)"
            results["bullet_length"]["details"].append(f"{status}: '{bullet[:50]}...'")

        # Passive voice at start
        passive_patterns = [
            r"^was\s+\w+ed", r"^were\s+\w+ed", r"^been\s+\w+ed",
            r"^is\s+\w+ed", r"^are\s+\w+ed", r"^responsible\s+for",
            r"^helped\s+(to\s+)?", r"^worked\s+on",
        ]
        if any(re.search(p, bullet, re.IGNORECASE) for p in passive_patterns):
            passive_count += 1
            results["passive_voice"]["details"].append(f"Passive: '{bullet[:60]}...'")

    # Sub-scores (each 0-25, total 0-100)
    n = len(bullets)
    verb_score = (action_count / n * 25) if n else 0
    metric_score = (metric_count / n * 25) if n else 0
    length_score = (length_ok / n * 25) if n else 0
    passive_penalty = (passive_count / n * 25) if n else 0

    results["action_verbs"]["count"] = action_count
    results["quantifiable"]["count"] = metric_count
    results["bullet_length"]["ok"] = length_ok
    results["passive_voice"]["count"] = passive_count

    results["score"] = round(max(0, verb_score + metric_score + length_score - passive_penalty), 1)

    return results


# ── Phase 4: Section Completeness (25%) ──────────────────────────────────

def score_completeness(sections: dict) -> dict:
    """Score section completeness."""
    results = {
        "score": 0,
        "summary": {"present": False, "details": ""},
        "skills": {"present": False, "count": 0, "details": ""},
        "education": {"present": False, "details": ""},
        "experience": {"present": False, "roles": 0, "details": ""},
    }

    # Summary check (3-4 sentences)
    summary = sections.get("summary", "")
    if summary:
        sentences = [s.strip() for s in re.split(r"[.!?]+", summary) if len(s.strip()) > 10]
        if len(sentences) >= 2:
            results["summary"]["present"] = True
            results["summary"]["details"] = f"{len(sentences)} sentences"
        else:
            results["summary"]["details"] = f"Only {len(sentences)} sentence(s) — aim for 3-4"
    else:
        results["summary"]["details"] = "No summary section found"

    # Skills check (5-15 skills)
    skills_text = sections.get("skills", "")
    if skills_text:
        # Split by common delimiters
        skills = re.split(r"[,\|•\-\n\t·]", skills_text)
        skills = [s.strip() for s in skills if len(s.strip()) > 1 and not re.match(r"^(skill|technical|core|competenc)", s.lower())]
        if len(skills) >= 5:
            results["skills"]["present"] = True
            results["skills"]["count"] = len(skills)
            results["skills"]["details"] = f"{len(skills)} skills listed"
        else:
            results["skills"]["count"] = len(skills)
            results["skills"]["details"] = f"Only {len(skills)} skills — aim for 5-10"
    else:
        results["skills"]["details"] = "No skills section found"

    # Education check (degree + school + dates)
    edu_text = sections.get("education", "")
    if edu_text:
        has_degree = bool(re.search(r"(bachelor|master|phd|doctorate|b\.s|m\.s|b\.a|m\.a|mba|msc|bsc|btech|mtech|degree)", edu_text, re.IGNORECASE))
        has_school = bool(re.search(r"(university|institute|college|school of)", edu_text, re.IGNORECASE))
        has_dates = bool(re.search(r"\b(19|20)\d{2}\b", edu_text))
        if has_degree and has_school:
            results["education"]["present"] = True
            details_parts = []
            if has_degree: details_parts.append("degree")
            if has_school: details_parts.append("school")
            if has_dates: details_parts.append("dates")
            results["education"]["details"] = f"Has: {', '.join(details_parts)}"
        else:
            missing = []
            if not has_degree: missing.append("degree")
            if not has_school: missing.append("school")
            results["education"]["details"] = f"Missing: {', '.join(missing)}"
    else:
        results["education"]["details"] = "No education section found"

    # Experience check (roles with company + title + dates + bullets)
    exp_text = sections.get("experience", "")
    if exp_text:
        # Try to count job blocks by date patterns
        date_ranges = re.findall(
            r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec|January|February|March|April|May|June|July|August|September|October|November|December)[\s,]*\d{4}\s*[-–—to]+\s*(?:Present|Current|present|current|(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec|January|February|March|April|May|June|July|August|September|October|November|December)[\s,]*\d{4})",
            exp_text, re.IGNORECASE
        )
        if not date_ranges:
            date_ranges = re.findall(r"\b(19|20)\d{2}\b", exp_text)

        role_count = max(1, len(date_ranges) // 2) if date_ranges else 1
        exp_bullets = extract_bullets(exp_text)

        if role_count >= 1:
            results["experience"]["present"] = True
            results["experience"]["roles"] = role_count
            results["experience"]["details"] = f"{role_count} role(s), {len(exp_bullets)} bullets"
    else:
        results["experience"]["details"] = "No experience section found"

    # Calculate score (each section = 25 points)
    score = 0
    if results["summary"]["present"]: score += 25
    if results["skills"]["present"]: score += 25
    if results["education"]["present"]: score += 25
    if results["experience"]["present"]: score += 25
    results["score"] = score

    return results


# ── Report Formatting ────────────────────────────────────────────────────

def format_report(format_result: dict, keyword_result: dict,
                  content_result: dict, completeness_result: dict,
                  overall_score: float) -> str:
    """Format results as human-readable tree report."""
    lines = []
    lines.append(f"ATS Score: {overall_score}/100")
    lines.append("")

    # Format check
    if format_result["passed"]:
        issues_str = ""
        if not format_result["single_column"]:
            issues_str = " (multi-column warning)"
        lines.append(f"├── Format: ✅ PASS{issues_str}")
    else:
        lines.append("├── Format: ❌ FAIL")
        for issue in format_result["issues"]:
            lines.append(f"│   ├── {issue}")

    # Keywords
    kw_score = keyword_result["score"]
    matched = keyword_result["matched"]
    missing = keyword_result["missing"]
    lines.append(f"├── Keywords: {kw_score}/100 ({len(matched)}/{len(matched)+len(missing)} matched)")

    if matched:
        match_strs = []
        for kw, mtype, section in matched:
            if mtype != "exact":
                match_strs.append(f"{kw} ({mtype})")
            else:
                match_strs.append(kw)
        # Split into lines of ~5
        for i in range(0, len(match_strs), 5):
            chunk = ", ".join(match_strs[i:i+5])
            prefix = "│   ├── ✅ " if i == 0 else "│   │   "
            lines.append(f"{prefix}{chunk}")

    if missing:
        lines.append(f"│   └── ❌ MISSING: {', '.join(missing)}")

    # Content quality
    ct_score = content_result["score"]
    n = content_result["total_bullets"]
    av = content_result["action_verbs"]
    qn = content_result["quantifiable"]
    bl = content_result["bullet_length"]
    pv = content_result["passive_voice"]
    lines.append(f"├── Content: {ct_score}/100 ({n} bullets)")
    lines.append(f"│   ├── Action verbs: {av['count']}/{av['total']}")
    lines.append(f"│   ├── Metrics: {qn['count']}/{n} bullets with numbers")
    lines.append(f"│   ├── Bullet length: {bl['ok']}/{n} in range (10-30 words)")
    if pv["count"] > 0:
        lines.append(f"│   └── Passive voice: {pv['count']} bullets")
    else:
        lines.append(f"│   └── Passive voice: None ✅")

    # Completeness
    comp_score = completeness_result["score"]
    s = completeness_result["summary"]
    sk = completeness_result["skills"]
    e = completeness_result["education"]
    x = completeness_result["experience"]
    lines.append(f"└── Completeness: {comp_score}/100")
    lines.append(f"    ├── Summary: {'✅' if s['present'] else '❌'} {s['details']}")
    lines.append(f"    ├── Skills: {'✅' if sk['present'] else '❌'} {sk['details']}")
    lines.append(f"    ├── Education: {'✅' if e['present'] else '❌'} {e['details']}")
    lines.append(f"    └── Experience: {'✅' if x['present'] else '❌'} {x['details']}")

    return "\n".join(lines)


# ── Main ──────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="ATS Resume Scorer")
    parser.add_argument("--pdf", required=True, help="Path to resume PDF")
    parser.add_argument("--jd", help="Path to job description text file")
    parser.add_argument("--jd-text", help="Job description as inline string")
    parser.add_argument("--json", action="store_true", help="Output raw JSON")
    parser.add_argument("--top-n", type=int, default=20, help="Number of JD keywords to extract (default: 20)")
    args = parser.parse_args()

    # Load JD text
    if args.jd:
        with open(args.jd) as f:
            jd_text = f.read()
    elif args.jd_text:
        jd_text = args.jd_text
    else:
        print("Error: Provide --jd <file> or --jd-text <string>", file=sys.stderr)
        sys.exit(1)

    # Extract resume text
    if not os.path.exists(args.pdf):
        print(f"Error: PDF not found: {args.pdf}", file=sys.stderr)
        sys.exit(1)

    resume_text = extract_text_from_pdf(args.pdf)
    if not resume_text:
        print("Error: Could not extract text from PDF. Is it a text-based PDF?", file=sys.stderr)
        sys.exit(1)

    # Parse sections
    sections = parse_sections(resume_text)

    # Phase 1: Keywords
    jd_keywords = extract_jd_keywords(jd_text, top_n=args.top_n)
    keyword_result = score_keywords(jd_keywords, resume_text, sections)

    # Phase 2: Format compliance
    format_result = check_format_compliance(args.pdf, resume_text, sections)

    # Phase 3: Content quality
    content_result = score_content_quality(resume_text, sections)

    # Phase 4: Completeness
    completeness_result = score_completeness(sections)

    # Overall score
    if not format_result["passed"]:
        overall_score = 0
    else:
        overall_score = min(100, round(
            keyword_result["score"] * 0.50 +
            content_result["score"] * 0.25 +
            completeness_result["score"] * 0.25,
            1
        ))

    # Output
    if args.json:
        output = {
            "overall_score": overall_score,
            "format": format_result,
            "keywords": keyword_result,
            "content": content_result,
            "completeness": completeness_result,
        }
        print(json.dumps(output, indent=2))
    else:
        report = format_report(format_result, keyword_result, content_result, completeness_result, overall_score)
        print(report)

    # Return exit code based on score
    sys.exit(0 if overall_score >= 80 else 1)


if __name__ == "__main__":
    main()

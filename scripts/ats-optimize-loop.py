#!/usr/bin/env python3
"""
ATS Optimization Loop Script
Generates PDF from HTML, scores it, patches missing keywords, re-scores.
Loops until score >= target or max_iterations reached.

Usage:
  python3 scripts/ats-optimize-loop.py --html <resume.html> --jd <jd.txt> --pdf <output.pdf> [--target 90] [--max-iters 3]

Output: JSON with final score, iterations, missing keywords
"""

import argparse, json, os, re, subprocess, sys, tempfile

VENV_PYTHON = "/Users/rohithperumandla/.hermes/hermes-agent/venv/bin/python3"
CAREER_OPS = "/Users/rohithperumandla/job applications/career-ops"

def generate_pdf(html_path: str, pdf_path: str) -> bool:
    """Generate PDF from HTML using node generate-pdf.mjs."""
    result = subprocess.run(
        ["node", "generate-pdf.mjs", html_path, pdf_path, "--format=letter"],
        capture_output=True, text=True, cwd=CAREER_OPS, timeout=300
    )
    return result.returncode == 0

def run_ats_score(pdf_path: str, jd_path: str) -> dict:
    """Run ATS scorer and return parsed JSON."""
    result = subprocess.run(
        [VENV_PYTHON, "scripts/ats-score.py", "--pdf", pdf_path, "--jd", jd_path, "--json"],
        capture_output=True, text=True, cwd=CAREER_OPS, timeout=300
    )
    try:
        return json.loads(result.stdout)
    except json.JSONDecodeError:
        return {"overall_score": 0, "error": "Failed to parse ATS output"}

def get_missing_keywords(ats_result: dict) -> list:
    """Extract missing keywords from ATS result."""
    keywords = ats_result.get("keywords", {})
    return keywords.get("missing", [])

def get_content_issues(ats_result: dict) -> dict:
    """Extract content quality issues."""
    content = ats_result.get("content", {})
    return {
        "action_verb_issues": content.get("action_verbs", {}).get("details", []),
        "length_issues": content.get("bullet_length", {}).get("details", []),
        "score": content.get("score", 0),
    }

def patch_keywords_in_html(html_path: str, missing_keywords: list) -> bool:
    """
    Inject missing keywords into the HTML summary text.
    Appends keywords naturally to the professional summary.
    """
    if not missing_keywords:
        return False
    
    with open(html_path, 'r') as f:
        html = f.read()
    
    # Find the summary text div
    summary_match = re.search(r'(<div class="summary-text">)(.*?)(</div>)', html, re.DOTALL)
    if not summary_match:
        return False
    
    summary_text = summary_match.group(2)
    
    # Filter out company-specific noise keywords
    noise = {"nvidia", "amazon", "meta", "adobe", "creativex", "mission", "nouvelle", 
             "creative", "creatives", "advertisers", "within", "passion", "tools",
             "computer", "senior", "value", "long-term", "leveraging",
             "research engineer monetization", "intelligent", "intelligence", "unified",
             "monetization", "business", "problems", "ambiguous", "software"}
    
    real_missing = [k for k in missing_keywords if k.lower() not in noise]
    if not real_missing:
        return False
    
    # Check which keywords are actually missing from the full HTML
    html_lower = html.lower()
    truly_missing = [k for k in real_missing if k.lower() not in html_lower]
    
    if not truly_missing:
        return False
    
    # Append keywords to summary naturally
    keyword_str = ", ".join(truly_missing[:5])
    # Insert before the last sentence
    last_period = summary_text.rfind(".")
    if last_period > 0:
        new_summary = summary_text[:last_period+1] + f" Experience with {keyword_str}." + summary_text[last_period+1:]
    else:
        new_summary = summary_text + f" Experience with {keyword_str}."
    
    html = html.replace(summary_text, new_summary)
    
    with open(html_path, 'w') as f:
        f.write(html)
    
    return True

def main():
    parser = argparse.ArgumentParser(description="ATS Optimization Loop")
    parser.add_argument("--html", required=True, help="Path to resume HTML")
    parser.add_argument("--jd", required=True, help="Path to JD text file")
    parser.add_argument("--pdf", required=True, help="Path to output PDF")
    parser.add_argument("--target", type=float, default=90.0, help="Target ATS score")
    parser.add_argument("--max-iters", type=int, default=3, help="Max optimization iterations")
    args = parser.parse_args()
    
    results = {
        "iterations": [],
        "final_score": 0,
        "target": args.target,
        "achieved": False,
    }
    
    for i in range(args.max_iters + 1):
        iter_num = i + 1
        
        # Generate PDF
        if not generate_pdf(args.html, args.pdf):
            results["error"] = f"PDF generation failed on iteration {iter_num}"
            print(json.dumps(results))
            sys.exit(1)
        
        # Score it
        ats = run_ats_score(args.pdf, args.jd)
        score = ats.get("overall_score", 0)
        missing = get_missing_keywords(ats)
        content_issues = get_content_issues(ats)
        
        results["iterations"].append({
            "iteration": iter_num,
            "score": score,
            "missing_keywords": missing,
            "content_score": content_issues["score"],
        })
        
        print(f"  Iteration {iter_num}: Score {score:.1f} | Missing: {len(missing)} keywords | Content: {content_issues['score']:.1f}")
        
        if score >= args.target:
            results["final_score"] = score
            results["achieved"] = True
            print(f"\n✅ Target {args.target} achieved in {iter_num} iteration(s)!")
            print(json.dumps(results))
            return
        
        if i < args.max_iters:
            # Try patching
            patched = patch_keywords_in_html(args.html, missing)
            if not patched:
                print(f"  No patchable keywords found — accepting score {score:.1f}")
                results["final_score"] = score
                print(json.dumps(results))
                return
    
    results["final_score"] = score
    print(f"\n⚠️ Max iterations reached. Best score: {score:.1f} (target: {args.target})")
    print(json.dumps(results))

if __name__ == "__main__":
    main()

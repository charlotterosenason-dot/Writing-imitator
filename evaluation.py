"""Rule-based evaluation with actionable, non-authoritative feedback."""
from __future__ import annotations

import re
from style_engine import WORD_RE


def evaluate(text: str, instructions: str = "", profile: dict | None = None) -> dict:
    words = WORD_RE.findall(text)
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    requirements = [s.strip(" -*•\t") for s in re.split(r"[\n;]+|(?<=[.!?])\s+", instructions) if len(s.strip()) > 12]
    def tokens(value: str) -> list[str]:
        normalized = []
        for word in re.findall(r"[a-z0-9]+", value.lower()):
            # Small normalization catches common third-person/plural endings;
            # this remains a rough lexical signal, not semantic understanding.
            normalized.append(word[:-1] if len(word) > 4 and word.endswith("s") else word)
        return normalized

    text_tokens = tokens(text)
    coverage = []
    for item in requirements[:12]:
        required = tokens(item)
        needed = [w for w in required if len(w) > 2]
        matched = sum(any(t == w or (len(w) > 4 and t.startswith(w[:5])) for t in text_tokens) for w in needed)
        evidence = bool(needed) and matched / len(needed) >= 0.6
        coverage.append({"requirement": item[:180], "evidence": evidence})
    suggestions = []
    if len(words) < 100: suggestions.append("The response is brief; check whether each required point has enough explanation or evidence.")
    if len(paras) < 2 and len(words) > 120: suggestions.append("Consider splitting the response into paragraphs with one main purpose each.")
    if not re.search(r"[.!?]$", text.strip()): suggestions.append("Check the ending for a complete final sentence.")
    if not coverage: suggestions.append("Add assignment instructions to assess requirement coverage.")
    elif any(not item["evidence"] for item in coverage): suggestions.append("Review unmatched requirements and make sure each is addressed explicitly.")
    profile_note = "No style profile loaded." if not profile else f"Profile average sentence length: {profile.get('average_sentence_length', 'n/a')} words. Compare the draft manually; style fit is not a score."
    return {"word_count": len(words), "paragraph_count": len(paras), "requirement_coverage": coverage,
            "coverage_summary": f"{sum(x['evidence'] for x in coverage)}/{len(coverage)} requirement phrases appear verbatim or near-verbatim." if coverage else "Not assessed.",
            "clarity_and_organization_suggestions": suggestions or ["No basic structural issues detected. Read aloud and verify that each claim is clear and supported."],
            "style_consistency": profile_note,
            "limitations": "Phrase matching is a rough signal, not semantic grading. Review feedback and follow your instructor's rules."}

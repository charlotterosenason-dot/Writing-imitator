"""Local and explainable analysis of writing samples.

Counts are measured directly. Complex grammar and rhetorical traits are reported
as transparent lexical proxies so the profile does not overstate what heuristics
can determine.
"""
from __future__ import annotations

import re
from collections import Counter
from datetime import datetime, timezone
from statistics import median

WORD_RE = re.compile(r"\b[\w’'-]+\b", re.UNICODE)
HEADING_RE = re.compile(r"(?im)^\s*(SAMPLE\s*\d+\s*[:.\-–—]?\s*[^\r\n]*)\s*$")
TITLE_ABBREVIATIONS = {"mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st"}
NON_NAME_CAPITALIZED = {"the", "this", "these", "those", "she", "he", "they", "we", "i", "her", "his", "there", "in", "as", "overall", "specifically", "so", "after", "first", "having", "moving", "during", "instead", "for", "from", "with", "by", "but", "because", "yet", "when", "while", "although", "then"}
TOPIC_WORDS = {
    "ap language": {"class", "women", "speech", "rhetoric", "rhetorical", "audience", "graduation", "gatsby", "myrtle", "tom", "daisy", "albright", "fitzgerald", "wealth", "social", "valley", "ashes"},
    "ap world history": {"dynasty", "dynasties", "tribute", "system", "silk", "road", "confucianism", "neoconfucianism", "china", "asia", "song", "yuan", "ming", "trade", "emperor", "emperors"},
    "aerospace": {"safety", "factor", "yield", "stress", "material", "materials", "engineering", "aerospace", "load", "failure"},
}
TRANSITIONS = ("however", "therefore", "also", "furthermore", "for example", "in addition", "in contrast", "as a result", "first", "finally", "because", "although", "on the other hand", "consequently", "while", "although", "instead")
STOP = set("the a an and or but if so to of in on for with at by from is are was were be been it this that as i my we you your they their he she his her these those which who what when where how can could would should will has have had do does did not no than then its into about".split())
ACADEMIC = ("argues", "demonstrates", "suggests", "indicates", "reveals", "illustrates", "conveys", "depicts", "signifies", "establishes", "reinforces", "implies", "emphasizes", "supports")
ANALYTICAL = ("argues", "demonstrates", "suggests", "indicates", "reveals", "because", "therefore", "shows", "supports", "implies", "means")
SUBORDINATORS = ("because", "although", "though", "while", "when", "if", "since", "unless", "whereas", "which", "who", "that")
COORDINATORS = ("and", "but", "or", "yet", "so")
CANONICAL_TITLES = {
    "SAMPLE 1 AP LANG ESSAY": "SAMPLE 1 AP LANG ESSAY",
    "SAMPLE 2 AP WORLD ESSAY": "SAMPLE 2 AP WORLD ESSAY",
    "SAMPLE 3 AEROSPACE RESPONSE": "SAMPLE 3 AEROSPACE RESPONSE:",
    "SAMPLE 4 AP LANG RESPONSE": "SAMPLE 4 AP LANG RESPONSE ANOTHER ONE:",
}

CLAIM_CUES = ("argues", "claims", "contends", "maintains", "believes", "the main", "this shows")
EVIDENCE_CUES = ("for example", "for instance", "according to", "in the text", "in the passage", "the quote", "the evidence", "such as")
INTERPRETATION_CUES = ("this shows", "this suggests", "this means", "demonstrates", "reveals", "indicates", "because", "which means")
SIGNIFICANCE_CUES = ("matters", "important", "significant", "therefore", "as a result", "ultimately", "which means", "this is why")
HEDGE_CUES = ("may", "might", "could", "perhaps", "possibly", "appears", "seems", "often", "tends to")
EMPHASIS_CUES = ("clearly", "certainly", "always", "never", "must", "proves", "undoubtedly")


def split_labeled_samples(text: str, default_name: str = "Pasted sample") -> list[tuple[str, str]]:
    matches = list(HEADING_RE.finditer(text))
    if not matches:
        body = text.strip()
        return [(default_name, body)] if body else []
    result: list[tuple[str, str]] = []
    prefix = text[:matches[0].start()].strip()
    if prefix:
        result.append((default_name, prefix))
    for i, match in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[match.end():end].strip()
        if body:
            result.append((match.group(1).strip(), body))
    return result


def _words(text: str) -> list[str]:
    return WORD_RE.findall(text)


def _base_word(word: str) -> str:
    return re.sub(r"(?:['’]s)$", "", word.lower())


def _sentences(text: str) -> list[str]:
    boundaries = []
    for match in re.finditer(r"[.!?]+[\"'’”)]*(?=\s+|$)", text):
        before = text[:match.start()]
        token = re.search(r"(?:\b[A-Za-z]+(?:\.[A-Za-z]+)+|\b\w+\.?|\b[A-Z])$", before, re.I)
        previous = token.group(0).rstrip(".").lower() if token else ""
        if previous in TITLE_ABBREVIATIONS:
            continue
        if match.group(0).startswith(".") and match.start() and match.end() < len(text) and text[match.start()-1].isdigit() and text[match.end()].isdigit():
            continue
        boundaries.append(match.end())
    result, start = [], 0
    for end in boundaries:
        result.append(text[start:end].strip())
        start = end
    result.append(text[start:].strip())
    return [p for p in result if _words(p)]


def _paragraphs_with_method(text: str) -> tuple[list[str], str, str]:
    """Find paragraphs while distinguishing explicit boundaries from lost formatting."""
    blank_line_parts = [p.strip() for p in re.split(r"\n[ \t]*\n+", text) if p.strip()]
    if len(blank_line_parts) > 1:
        return blank_line_parts, "blank-line breaks", "high"

    lines = [line.strip() for line in text.splitlines() if line.strip()]
    prose_lines = lines[1:] if lines and _heading_paragraph(lines[0]) else lines
    # The archive contains essays pasted with one newline between full paragraphs.
    # Only treat those newlines as paragraph boundaries when each line is a
    # substantial prose block, avoiding the common case of wrapped short lines.
    if len(prose_lines) >= 2 and all(len(_words(line)) >= 20 for line in prose_lines):
        return lines, "single-line-break paragraph separators", "medium"

    body = text.strip()
    if not body:
        return [], "empty", "unknown"
    return [body], "continuous block; paragraph breaks unavailable", "unknown"


def _paragraphs(text: str) -> list[str]:
    return _paragraphs_with_method(text)[0]


def _heading_paragraph(paragraph: str) -> bool:
    words = _words(paragraph)
    if not words:
        return False
    if len(words) > 12:
        return False
    title_probe = re.sub(r"\b(?:B\.C\.E\.|C\.E\.|U\.S\.)", "CE", paragraph, flags=re.I)
    if re.search(r"[.!?]", title_probe):
        return False
    # Title-like first paragraphs (e.g. "The Great Gatsby — Myrtle and Social Class")
    # are excluded from organization statistics, but their text remains archived.
    return paragraph.strip().isupper() or (len(words) <= 10 and any(c.isupper() for c in paragraph) and not paragraph.strip().endswith((",", ";", ":")))


def _analysis_text(text: str) -> str:
    paragraphs = _paragraphs(text)
    if paragraphs and _heading_paragraph(paragraphs[0]):
        first = paragraphs[0]
        return text.replace(first, "", 1).strip()
    return text.strip()


def _phrases(text: str, n: int) -> Counter:
    tokens = [w.lower() for w in _words(text)]
    found = Counter(" ".join(tokens[i:i+n]) for i in range(max(0, len(tokens)-n+1)))
    return Counter({phrase: count for phrase, count in found.items() if count > 1 and sum(w not in STOP for w in phrase.split()) >= 2})


def _subject(name: str, explicit_subject: str | None = None) -> str:
    if explicit_subject and explicit_subject.strip() and explicit_subject.strip().lower() not in {"infer from title", "unspecified"}:
        label = explicit_subject.strip()
        normalized = label.lower()
        if "lang" in normalized or "literary" in normalized or "rhetoric" in normalized:
            return "AP Language · rhetorical/literary analysis"
        if "world history" in normalized or "ap world" in normalized:
            return "AP World History · historical explanation"
        if any(token in normalized for token in ("aerospace", "engineering", "technology", "technical")):
            return f"{label} · technical explanation"
        return f"{label} · user-labeled context"
    upper = name.upper()
    if "AP LANG" in upper:
        return "AP Language · rhetorical/literary analysis"
    if "AP WORLD" in upper:
        return "AP World History · historical explanation"
    if any(token in upper for token in ("APUSH", "AP U.S. HISTORY", "AP US HISTORY")):
        return "AP U.S. History · historical argument"
    if "AEROSPACE" in upper:
        return "Aerospace · technical explanation"
    if any(token in upper for token in ("ODYSSEY", "ODDESY", "PENELOPIAD", "HONORS ENGLISH", "LITERATURE")):
        return "English literature · literary analysis"
    if any(token in upper for token in ("ARGUMENTATIVE", "ARGUMENATIVE", "PERSUASIVE")):
        return "Argumentative writing · evidence-based argument"
    if "MEMOIR" in upper or "PERSONAL NARRATIVE" in upper:
        return "Personal narrative · memoir"
    return "Unclassified · inferred from sample title"


def _assignment_type(name: str, subject: str) -> str:
    upper = f"{name} {subject}".upper()
    if "MEMOIR" in upper or "PERSONAL NARRATIVE" in upper:
        return "personal narrative"
    if any(token in upper for token in ("ARGUMENTATIVE", "ARGUMENATIVE", "PERSUASIVE")):
        return "argumentative essay"
    if any(token in upper for token in ("APUSH", "AP WORLD", "HISTORY")):
        return "historical explanation or argument"
    if any(token in upper for token in ("AEROSPACE", "ENGINEERING", "TECHNICAL")):
        return "technical explanation"
    if any(token in upper for token in ("LANG", "ENGLISH", "ODYSSEY", "ODDESY", "PENELOPIAD", "LITERATURE")):
        return "literary or academic analysis"
    return "general writing"


def _paragraph_development(paragraphs: list[str]) -> dict:
    """Report paragraph-level lexical move signals without claiming semantic quality."""
    def has_cue(paragraph: str, cues: tuple[str, ...]) -> bool:
        lowered = paragraph.lower()
        return any(cue in lowered for cue in cues)

    records = []
    for paragraph in paragraphs:
        sentences = _sentences(paragraph)
        records.append({
            "word_count": len(_words(paragraph)),
            "sentence_count": len(sentences),
            "claim_signal": has_cue(paragraph, CLAIM_CUES),
            "evidence_signal": has_cue(paragraph, EVIDENCE_CUES),
            "interpretation_signal": has_cue(paragraph, INTERPRETATION_CUES),
            "significance_signal": has_cue(paragraph, SIGNIFICANCE_CUES),
        })
    total = len(records)
    count = lambda key: sum(bool(item[key]) for item in records)
    return {
        "paragraph_sentence_counts": [item["sentence_count"] for item in records],
        "mean_sentences_per_paragraph": round(sum(item["sentence_count"] for item in records) / total, 2) if total else 0,
        "paragraphs_with_claim_signals": count("claim_signal"),
        "paragraphs_with_evidence_signals": count("evidence_signal"),
        "paragraphs_with_interpretation_signals": count("interpretation_signal"),
        "paragraphs_with_significance_signals": count("significance_signal"),
        "paragraphs_with_evidence_and_interpretation": sum(item["evidence_signal"] and item["interpretation_signal"] for item in records),
        "paragraphs_with_interpretation_and_significance": sum(item["interpretation_signal"] and item["significance_signal"] for item in records),
        "opening_paragraph_signals": {key: records[0][key] for key in ("claim_signal", "evidence_signal", "interpretation_signal", "significance_signal")} if records else {},
        "closing_paragraph_signals": {key: records[-1][key] for key in ("claim_signal", "evidence_signal", "interpretation_signal", "significance_signal")} if records else {},
        "method_note": "Paragraph development counts are lexical move signals and co-occurrences. They do not prove that a claim or evidence is logically strong.",
    }


def _essay_organization(paragraphs: list[str], boundary_confidence: str) -> dict:
    """Capture observable essay-position patterns and small structural excerpts.

    The sentences are positional candidates, not semantic judgments. This keeps
    the profile concrete while avoiding claims that a lexical heuristic has
    understood an argument's meaning.
    """
    if boundary_confidence not in {"high", "medium"} or len(paragraphs) < 3:
        return {"eligible": False, "reason": "Reliable boundaries and at least three paragraphs are required."}
    intro_sentences = _sentences(paragraphs[0])
    body_sentences = [_sentences(paragraph)[0] for paragraph in paragraphs[1:-1] if _sentences(paragraph)]
    closing_sentences = _sentences(paragraphs[-1])
    thesis_candidate = intro_sentences[-1] if intro_sentences else ""
    return {
        "eligible": bool(thesis_candidate and body_sentences and closing_sentences),
        "paragraph_count": len(paragraphs),
        "body_paragraph_count": max(0, len(paragraphs) - 2),
        "introduction": {
            "word_count": len(_words(paragraphs[0])),
            "sentence_count": len(intro_sentences),
            "final_sentence_candidate": thesis_candidate,
            "candidate_position": "final sentence of opening paragraph",
        },
        "body": {
            "paragraph_count": len(body_sentences),
            "topic_sentence_candidates": body_sentences,
        },
        "conclusion": {
            "word_count": len(_words(paragraphs[-1])),
            "sentence_count": len(closing_sentences),
            "opening_sentence": closing_sentences[0] if closing_sentences else "",
            "final_sentence": closing_sentences[-1] if closing_sentences else "",
        },
        "method_note": "First/last positions and sentence excerpts are observable structure cues. Thesis, topic-sentence, and synthesis labels are candidates, not semantic proof.",
    }


def _essay_organization_profile(individual: list[dict]) -> dict:
    eligible = [sample for sample in individual
                if sample.get("essay_organization", {}).get("eligible")]
    counts = Counter(sample["essay_organization"]["paragraph_count"] for sample in eligible)
    body_counts = Counter(sample["essay_organization"]["body_paragraph_count"] for sample in eligible)
    introductions = [sample["essay_organization"]["introduction"]["word_count"] for sample in eligible]
    conclusions = [sample["essay_organization"]["conclusion"]["word_count"] for sample in eligible]
    return {
        "sample_count": len(eligible),
        "sample_names": [sample["name"] for sample in eligible],
        "paragraph_count_distribution": {str(key): counts[key] for key in sorted(counts)},
        "body_paragraph_count_distribution": {str(key): body_counts[key] for key in sorted(body_counts)},
        "introduction_word_count": _numeric_summary(introductions),
        "conclusion_word_count": _numeric_summary(conclusions),
        "observed_arc": (
            "For these reliably segmented samples, the opening paragraph is followed by distinct body paragraphs and a final paragraph; the opening paragraph's last sentence and each body's first sentence are supplied as structural candidates."
            if eligible else "Not enough reliably segmented multi-paragraph samples to describe an essay arc."
        ),
        "samples": [{
            "sample_name": sample["name"],
            "subject": sample["subject_context"],
            "paragraph_count": sample["essay_organization"]["paragraph_count"],
            "body_paragraph_count": sample["essay_organization"]["body_paragraph_count"],
            "introduction_thesis_candidate": sample["essay_organization"]["introduction"]["final_sentence_candidate"],
            "body_topic_sentence_candidates": sample["essay_organization"]["body"]["topic_sentence_candidates"],
            "conclusion_opening_sentence": sample["essay_organization"]["conclusion"]["opening_sentence"],
            "conclusion_final_sentence": sample["essay_organization"]["conclusion"]["final_sentence"],
        } for sample in eligible],
        "method_note": "The saved phrases are local sample excerpts. Positional heuristics identify candidates; they do not certify semantic thesis/body alignment.",
    }


def canonical_sample_title(name: str) -> str:
    normalized = name.upper().rstrip(":")
    return next((value for key, value in CANONICAL_TITLES.items() if normalized == key), name)


def _sample_profile(name: str, text: str, explicit_subject: str | None = None) -> dict:
    original_paragraphs, original_method, original_confidence = _paragraphs_with_method(text)
    has_explicit_title = bool(original_paragraphs and _heading_paragraph(original_paragraphs[0]))
    text = _analysis_text(text)
    tokens = _words(text)
    folded = [w.lower() for w in tokens]
    counts = Counter(folded)
    sentences = _sentences(text)
    sentence_lengths = [len(_words(s)) for s in sentences]
    if original_method == "blank-line breaks" and has_explicit_title:
        paragraphs = [p for p in original_paragraphs[1:] if not _heading_paragraph(p)]
        paragraph_method, paragraph_confidence = original_method, original_confidence
    else:
        detected_paragraphs, paragraph_method, paragraph_confidence = _paragraphs_with_method(text)
        paragraphs = [p for p in detected_paragraphs if not _heading_paragraph(p)]
    paragraph_lengths = [len(_words(p)) for p in paragraphs]
    avg_sentence = sum(sentence_lengths) / len(sentence_lengths) if sentence_lengths else 0
    avg_paragraph = sum(paragraph_lengths) / len(paragraph_lengths) if paragraph_lengths else 0
    essay_organization = _essay_organization(paragraphs, paragraph_confidence)
    openers = Counter(((_words(s)[0].lower() if _words(s) else "")) for s in sentences)
    proper = Counter(re.findall(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b", text))
    proper = Counter({phrase: count for phrase, count in proper.items() if phrase.split()[0].lower() not in NON_NAME_CAPITALIZED})
    proper_words = {_base_word(part) for phrase in proper for part in phrase.split()}
    openers = Counter({word: count for word, count in openers.items() if word and word not in proper_words})
    openers.pop("", None)
    academic_counts = {w: counts[w] for w in ACADEMIC if counts[w]}
    analytical_counts = {w: counts[w] for w in ANALYTICAL if counts[w]}
    subordinating_count = sum(counts[w] for w in SUBORDINATORS)
    coordinating_count = sum(counts[w] for w in COORDINATORS)
    complex_proxy = sum(any(re.search(r"\b" + w + r"\b", s, re.I) for w in SUBORDINATORS) for s in sentences)
    compound_proxy = sum(any(re.search(r"\b" + w + r"\b", s, re.I) for w in COORDINATORS) for s in sentences)
    # Topic terms are surface-form candidates, never interpreted as style.
    content = Counter(w for w in folded if w not in STOP and len(w) > 2)
    subject_key = "ap language" if "AP LANG" in name.upper() or (explicit_subject and "lang" in explicit_subject.lower()) else "ap world history" if "AP WORLD" in name.upper() or (explicit_subject and "world" in explicit_subject.lower()) else "aerospace" if "AEROSPACE" in name.upper() or (explicit_subject and any(x in explicit_subject.lower() for x in ("aerospace", "engineering", "technology", "technical"))) else ""
    topic_words = proper_words | (TOPIC_WORDS.get(subject_key, set()) if subject_key else set().union(*TOPIC_WORDS.values()))
    style_terms = Counter({w: c for w, c in content.items() if _base_word(w) not in topic_words})
    topic_candidates = Counter({phrase: count for phrase, count in proper.items()})
    for word in topic_words:
        if content[word] and not any(word in phrase.lower().split() for phrase in proper):
            topic_candidates[word] = content[word]
    transitions = {phrase: len(re.findall(r"\b" + re.escape(phrase) + r"\b", text, re.I)) for phrase in TRANSITIONS}
    transitions = {k: v for k, v in transitions.items() if v}
    formal_markers = sum(counts[w] for w in ("therefore", "furthermore", "thus", "moreover", "consequently", "nevertheless"))
    contractions = len(re.findall(r"\b\w+(?:n't|'re|'ve|'ll|'d|'m)\b", text, re.I))
    hedges = {phrase: len(re.findall(r"\b" + re.escape(phrase) + r"\b", text, re.I)) for phrase in HEDGE_CUES}
    emphasis = {phrase: len(re.findall(r"\b" + re.escape(phrase) + r"\b", text, re.I)) for phrase in EMPHASIS_CUES}
    hedges = {phrase: count for phrase, count in hedges.items() if count}
    emphasis = {phrase: count for phrase, count in emphasis.items() if count}
    first_person = counts["i"] + counts["we"] + counts["my"] + counts["our"]
    evidence = {"quote/quotation markers": len(re.findall(r'[“"]|\b(quote|quotation)\b', text, re.I)),
                "example markers": sum(counts[w] for w in ("example", "instance", "such")),
                "evidence/interpretation verbs": sum(counts[w] for w in ("shows", "demonstrates", "suggests", "indicates", "reveals", "illustrates", "supports")),
                "causal markers": sum(counts[w] for w in ("because", "therefore", "since", "as a result", "due")),
                "evidence introduction phrases": sum(len(re.findall(r"\b" + phrase + r"\b", text, re.I)) for phrase in ("according to", "for example", "for instance", "in the text", "in the passage"))}
    analytic_hits = sum(analytical_counts.values())
    descriptive_hits = sum(counts[w] for w in ("is", "are", "was", "were", "has", "have", "describes", "depicts"))
    punctuation = {label: text.count(mark) for label, mark in (("commas", ","), ("semicolons", ";"), ("colons", ":"), ("parentheses open", "("), ("parentheses close", ")"), ("dashes", "—"), ("exclamation marks", "!"), ("question marks", "?"))}
    phrase_counts = _phrases(text, 3)
    topic_phrases = Counter({phrase: count for phrase, count in phrase_counts.items() if set(phrase.split()) & topic_words})
    style_phrases = Counter({phrase: count for phrase, count in phrase_counts.items() if not set(phrase.split()) & topic_words})
    repeated_phrases = style_phrases.most_common(8)
    unique_ratio = len(set(folded)) / len(folded) if folded else 0
    style_tokens = [word for word in folded if _base_word(word) not in topic_words]
    style_unique_ratio = len(set(style_tokens)) / len(style_tokens) if style_tokens else 0
    short = sum(n < 12 for n in sentence_lengths)
    long = sum(n >= 25 for n in sentence_lengths)
    median_sentence = median(sentence_lengths) if sentence_lengths else 0
    direct_signal = sum(bool(re.match(r"^(I|We|This|These|The|It)\b", s)) for s in sentences)
    return {
        "name": name, "subject_context": _subject(name, explicit_subject), "word_count": len(tokens), "sentence_count": len(sentences), "paragraph_count": len(paragraphs),
        "assignment_type": _assignment_type(name, explicit_subject or ""),
        "sentence_length_range": [min(sentence_lengths), max(sentence_lengths)] if sentence_lengths else [0, 0],
        "sentence_construction": {"average_words": round(avg_sentence, 1), "median_words": median_sentence,
                                  "range_words": [min(sentence_lengths), max(sentence_lengths)] if sentence_lengths else [0, 0],
                                  "short_under_12_words": short, "middle_12_to_24_words": len(sentence_lengths)-short-long, "long_25_plus_words": long,
                                  "compound_sentence_proxy_count": compound_proxy, "complex_sentence_proxy_count": complex_proxy,
                                  "sentence_connective_word_count": coordinating_count + subordinating_count,
                                  "common_openings": [{"word": w, "count": c} for w, c in openers.most_common(8)],
                                  "direct_opening_sentence_count": direct_signal,
                                  "method_note": "Compound/complex counts are connective-word proxies; punctuation and clauses can create false positives or negatives."},
        "vocabulary_diction": {"unique_word_ratio": round(unique_ratio, 3), "style_vocabulary_unique_word_ratio": round(style_unique_ratio, 3), "unique_words": len(set(folded)),
                               "mean_word_characters": round(sum(len(word) for word in folded) / max(len(folded), 1), 2),
                               "words_over_8_characters": sum(len(word) > 8 for word in folded),
                               "formal_markers": formal_markers, "contractions": contractions,
                               "academic_rhetorical_verbs": academic_counts,
                               "repeated_style_terms": [{"word": w, "count": c} for w, c in style_terms.most_common(10)],
                               "repeated_style_phrases": [{"phrase": p, "count": c} for p, c in style_phrases.most_common(12)],
                               "repeated_three_word_phrases": [{"phrase": p, "count": c} for p, c in repeated_phrases],
                               "repeated_topic_phrases": [{"phrase": p, "count": c} for p, c in topic_phrases.most_common(8)],
                               "transitions": transitions,
                               "topic_terms_and_proper_nouns": [{"term": w, "count": c} for w, c in topic_candidates.most_common(25)],
                               "topic_term_note": "Capitalized names and subject-specific terms are listed separately and excluded from style vocabulary by conservative heuristics; technical and historical terms can still be misclassified.",
                               "avoidance_note": "No avoided words are inferred from absence; a word missing from a finite sample is not evidence that the writer avoids it."},
        "tone_voice": {"first_person_references": first_person, "second_person_references": counts["you"] + counts["your"],
                       "analytical_signal_counts": analytical_counts, "analytical_marker_total": analytic_hits,
                       "descriptive_verb_proxy_total": descriptive_hits,
                       "assertive_claim_markers": sum(counts[w] for w in ("argues", "claims", "must", "should", "proves")),
                       "hedging_signals": hedges, "emphasis_signals": emphasis,
                       "rhetorical_questions": text.count("?"),
                       "interpretation": "Voice labels are not inferred as facts; counts show visible signals only."},
        "paragraph_organization": {"word_counts": paragraph_lengths, "average_words": round(avg_paragraph, 1),
                                   "median_words": median(paragraph_lengths) if paragraph_lengths else 0,
                                   "range_words": [min(paragraph_lengths), max(paragraph_lengths)] if paragraph_lengths else [0, 0],
                                   "sentence_counts": [len(_sentences(p)) for p in paragraphs],
                                   "paragraph_boundary_method": paragraph_method,
                                   "paragraph_boundary_confidence": paragraph_confidence,
                                   "paragraph_openers": [(_words(p)[0] if _words(p) else "") for p in paragraphs],
                                   "ending_sentence_openers": [(_words(_sentences(p)[-1])[0] if _sentences(p) and _words(_sentences(p)[-1]) else "") for p in paragraphs],
                                   "opening_claim_markers": sum(len(re.findall(r"\b" + phrase + r"\b", paragraphs[0], re.I)) for phrase in ("argues", "claims", "this essay", "this response")) if paragraphs else 0,
                                   "final_paragraph_conclusion_markers": sum(len(re.findall(r"\b" + phrase + r"\b", paragraphs[-1], re.I)) for phrase in ("in conclusion", "overall", "ultimately", "therefore")) if paragraphs else 0},
        "paragraph_development": _paragraph_development(paragraphs),
        "essay_organization": essay_organization,
        "argumentation_reasoning": {"analytical_signal_counts": analytical_counts, "cause_effect_signal_count": evidence["causal markers"],
                                    "claim markers": sum(counts[w] for w in ("argues", "claims", "asserts", "contends")),
                                    "explanation signal count": sum(counts[w] for w in ("because", "this", "these", "means", "shows")),
                                    "evidence": evidence,
                                    "caution": "These are word/phrase counts, not a judgment about argument quality or whether evidence supports a claim."},
        "punctuation_mechanics": {**punctuation, "per_100_words": {k: round(v * 100 / max(len(tokens), 1), 2) for k, v in punctuation.items()},
                                  "sentence_length_variation_words": max(sentence_lengths)-min(sentence_lengths) if sentence_lengths else 0},
        "distinguishing_note": f"{_subject(name)}; {len(tokens)} words across {len(sentences)} detected sentences and {len(paragraphs)} non-heading paragraphs. Compare these measurements with the other samples; they describe this text rather than a fixed trait.",
        "excerpts": [{"source": name, "text": " ".join(sentences[:2])[:420]}] if sentences else [],
    }


def _numeric_summary(values: list[int | float]) -> dict:
    return {
        "count": len(values),
        "average": round(sum(values) / len(values), 1) if values else 0,
        "median": median(values) if values else 0,
        "range": [min(values), max(values)] if values else [0, 0],
    }


def _paragraph_style_profile(individual: list[dict]) -> dict:
    reliable = [sample for sample in individual
                if sample.get("paragraph_organization", {}).get("paragraph_boundary_confidence") in {"high", "medium"}]
    word_counts = [count for sample in reliable for count in sample["paragraph_organization"]["word_counts"]]
    sentence_counts = [count for sample in reliable for count in sample["paragraph_organization"]["sentence_counts"]]
    by_role: dict[str, list[tuple[int, int]]] = {"opening": [], "body": [], "closing": []}
    role_sample_count = 0
    for sample in reliable:
        org = sample["paragraph_organization"]
        pairs = list(zip(org["word_counts"], org["sentence_counts"]))
        if len(pairs) < 3:
            continue
        role_sample_count += 1
        by_role["opening"].append(pairs[0])
        by_role["body"].extend(pairs[1:-1])
        by_role["closing"].append(pairs[-1])
    roles = {}
    for role, pairs in by_role.items():
        roles[role] = {
            "paragraph_count": len(pairs),
            "word_count": _numeric_summary([pair[0] for pair in pairs]),
            "sentence_count": _numeric_summary([pair[1] for pair in pairs]),
        }
    return {
        "paragraphs_measured": len(word_counts),
        "samples_with_detectable_paragraph_boundaries": [sample["name"] for sample in reliable],
        "samples_with_unknown_paragraph_boundaries": [sample["name"] for sample in individual if sample not in reliable],
        "word_count": _numeric_summary(word_counts),
        "sentence_count": _numeric_summary(sentence_counts),
        "role_profiles": roles,
        "role_sample_count": role_sample_count,
        "role_note": "Opening/body/closing are positional labels used only for samples with at least three confidently detected paragraphs; they do not imply a required essay template.",
        "boundary_note": "Blank-line and substantial single-line paragraph boundaries are measured. Continuous text with no usable separators is excluded from aggregate paragraph-length guidance.",
    }


def _summary(individual: list[dict], combined: dict, variations: dict) -> str:
    s = combined["sentence_construction"]
    v = combined["vocabulary_diction"]
    tone = combined["tone_voice"]
    p = combined["paragraph_organization"]
    development = combined["paragraph_development"]
    ev = combined["argumentation_reasoning"]["evidence"]
    trans = v["transitions"]
    common_trans = ", ".join(f"{k} ({n})" for k, n in sorted(trans.items(), key=lambda x: (-x[1], x[0]))[:3]) or "few tracked transition phrases"
    ranges = "; ".join(f"{x['name'].rstrip(':')} ({x['sentence_construction']['average_words']} words; {x['sentence_construction']['range_words'][0]}–{x['sentence_construction']['range_words'][1]})" for x in individual)
    subjects = "; ".join(f"{subject} ({len(names)} sample{'s' if len(names) != 1 else ''})" for subject, names in variations.items())
    hedges = sum(tone.get("hedging_signals", {}).values())
    emphasis = sum(tone.get("emphasis_signals", {}).values())
    summary = (
        f"Across {combined['word_count']} words in {len(individual)} samples, sentences average {s['average_words']} words (median {s['median_words']}; range {s['range_words'][0]}–{s['range_words'][1]}). There are {s['short_under_12_words']} sentences under 12 words, {s['middle_12_to_24_words']} in the 12–24 word band, and {s['long_25_plus_words']} at 25 words or more. Per-sample means and ranges are {ranges}. Common openings include {', '.join(x['word'] for x in s['common_openings'][:5]) or 'no strongly recurring opener'}; {s['direct_opening_sentence_count']} sentences start with a direct subject or demonstrative. Coordination and subordination counts are clause proxies, not definitive grammar labels.\n\n"
        f"Vocabulary diversity is {v['unique_word_ratio']} overall and {v['style_vocabulary_unique_word_ratio']} after flagged topic terms are excluded. Mean word length is {v.get('mean_word_characters', 0)} characters; {v.get('words_over_8_characters', 0)} tokens exceed eight characters. The profile counts {sum(v['academic_rhetorical_verbs'].values())} analytical verbs, {v['formal_markers']} formal-transition markers, and {v['contractions']} contractions. Frequent tracked transitions include {common_trans}. Repeated expressions and topic terms remain separate from style signals; names and subject vocabulary are not treated as voice. These counts describe word choices, not sophistication or quality.\n\n"
        f"Tone measures include {tone['first_person_references']} first-person references, {tone['assertive_claim_markers']} assertive markers, {hedges} hedge signals, and {emphasis} emphasis signals. Paragraphs average {p['average_words']} words and {development.get('mean_sentences_per_paragraph', 0)} sentences (range {p['range_words'][0]}–{p['range_words'][1]} words). {development.get('paragraphs_with_evidence_and_interpretation', 0)} paragraphs contain both an evidence cue and an interpretation cue; {development.get('paragraphs_with_interpretation_and_significance', 0)} contain both interpretation and significance cues. The corpus includes {ev['evidence/interpretation verbs']} evidence or interpretation verbs, {ev['example markers']} example markers, {ev['quote/quotation markers']} quotation markers, and {ev['causal markers']} causal markers. Co-occurrence is a lexical proxy and does not establish whether reasoning is sound.\n\n"
        f"The archive spans {subjects}. Sentence density, paragraph size, first-person presence, and evidence signals vary by assignment type. Generation selects matching examples when the prompt identifies a category and uses the master patterns cautiously otherwise. The profile does not infer avoided words from their absence or prescribe one essay structure. In a new draft, keep the assignment's claims and evidence central, then use relevant samples to guide how ideas are connected and developed."
    )
    return summary


def analyze_samples(samples: list[tuple[str, str] | tuple[str, str, str]]) -> dict:
    clean = [(str(item[0]), item[1], str(item[2]) if len(item) > 2 else "")
             for item in samples if len(item) >= 2 and isinstance(item[1], str) and item[1].strip()]
    if not clean:
        raise ValueError("Add at least one non-empty writing sample.")
    individual = []
    for index, (name, text, explicit_subject) in enumerate(clean):
        display_name = canonical_sample_title(name)
        individual.append(_sample_profile(display_name, text, explicit_subject))
    for sample in individual:
        peers = [other for other in individual if other is not sample]
        peer_sentence_average = sum(x["sentence_construction"]["average_words"] for x in peers) / len(peers) if peers else 0
        peer_paragraph_average = sum(x["paragraph_organization"]["average_words"] for x in peers) / len(peers) if peers else 0
        delta_sentence = round(sample["sentence_construction"]["average_words"] - peer_sentence_average, 1)
        delta_paragraph = round(sample["paragraph_organization"]["average_words"] - peer_paragraph_average, 1)
        sample["difference_from_other_samples"] = {
            "sentence_average_words_vs_peers": delta_sentence,
            "paragraph_average_words_vs_peers": delta_paragraph,
            "word_count_rank": 1 + sum(x["word_count"] > sample["word_count"] for x in individual),
            "subject_context": sample["subject_context"],
            "note": f"Mean sentence length is {abs(delta_sentence):.1f} words {'above' if delta_sentence > 0 else 'below' if delta_sentence < 0 else 'equal to'} the other-sample mean; mean paragraph length is {abs(delta_paragraph):.1f} words {'above' if delta_paragraph > 0 else 'below' if delta_paragraph < 0 else 'equal to'} peers. This is a measured comparison, not a quality judgment."
        }
    combined_text = "\n\n".join(_analysis_text(text) for _, text, _ in clean)
    combined_sample = _sample_profile("Combined", combined_text)
    paragraph_style = _paragraph_style_profile(individual)
    essay_organization = _essay_organization_profile(individual)
    measured_paragraph_words = [count for sample in individual
                                if sample["name"] in paragraph_style["samples_with_detectable_paragraph_boundaries"]
                                for count in sample["paragraph_organization"]["word_counts"]]
    measured_paragraph_sentences = [count for sample in individual
                                    if sample["name"] in paragraph_style["samples_with_detectable_paragraph_boundaries"]
                                    for count in sample["paragraph_organization"]["sentence_counts"]]
    combined_sample["paragraph_organization"].update({
        "word_counts": measured_paragraph_words,
        "average_words": paragraph_style["word_count"]["average"],
        "median_words": paragraph_style["word_count"]["median"],
        "range_words": paragraph_style["word_count"]["range"],
        "sentence_counts": measured_paragraph_sentences,
        "paragraph_boundary_confidence": "sample-aware; unknown-boundary samples excluded",
    })
    combined_sample["paragraph_count"] = paragraph_style["paragraphs_measured"]
    reliable_profiles = [sample for sample in individual
                         if sample["name"] in paragraph_style["samples_with_detectable_paragraph_boundaries"]]
    paragraph_signal_keys = ("paragraphs_with_claim_signals", "paragraphs_with_evidence_signals",
                             "paragraphs_with_interpretation_signals", "paragraphs_with_significance_signals",
                             "paragraphs_with_evidence_and_interpretation", "paragraphs_with_interpretation_and_significance")
    combined_sample["paragraph_development"].update({
        "paragraph_sentence_counts": measured_paragraph_sentences,
        "mean_sentences_per_paragraph": paragraph_style["sentence_count"]["average"],
        **{key: sum(sample["paragraph_development"].get(key, 0) for sample in reliable_profiles)
           for key in paragraph_signal_keys},
        "boundary_note": paragraph_style["boundary_note"],
    })
    subjects: dict[str, list[str]] = {}
    for sample in individual:
        subject = sample["subject_context"].split(" · ")[0]
        subjects.setdefault(subject, []).append(sample["name"])
    combined = {"name": "Combined", "word_count": combined_sample["word_count"],
                "sentence_count": combined_sample["sentence_count"], "paragraph_count": paragraph_style["paragraphs_measured"],
                "sentence_construction": combined_sample["sentence_construction"], "vocabulary_diction": combined_sample["vocabulary_diction"],
                "tone_voice": combined_sample["tone_voice"], "paragraph_organization": combined_sample["paragraph_organization"],
                "paragraph_development": combined_sample["paragraph_development"],
                "argumentation_reasoning": combined_sample["argumentation_reasoning"], "punctuation_mechanics": combined_sample["punctuation_mechanics"]}
    style_summary = _summary(individual, combined, subjects)
    assignment_types: dict[str, list[str]] = {}
    for sample in individual:
        assignment_types.setdefault(sample["assignment_type"], []).append(sample["name"])
    return {"schema_version": 6, "created_at": datetime.now(timezone.utc).isoformat(), "sample_count": len(clean),
            "word_count": combined["word_count"], "sentence_count": combined["sentence_count"], "paragraph_count": combined["paragraph_count"],
            "average_sentence_length": combined["sentence_construction"]["average_words"],
            "sentence_length_range": combined["sentence_construction"]["range_words"],
            "vocabulary_diversity": combined["vocabulary_diction"]["unique_word_ratio"],
            "individual_profiles": individual, "combined_profile": combined, "paragraph_style": paragraph_style,
            "essay_organization": essay_organization,
            "subject_variations": subjects,
            "assignment_type_variations": assignment_types,
            "excerpts": [excerpt for sample in individual for excerpt in sample["excerpts"]],
            "master_profile": {"core_voice": "The available evidence supports a variable rather than single fixed style; measured tendencies are summarized below.",
                               "sentence_construction": combined["sentence_construction"], "vocabulary_and_diction": combined["vocabulary_diction"],
                               "tone_and_voice": combined["tone_voice"], "argumentation_and_evidence": combined["argumentation_reasoning"],
                               "paragraph_organization": combined["paragraph_organization"], "paragraph_development": combined_sample["paragraph_development"],
                               "paragraph_style": paragraph_style,
                               "essay_organization": essay_organization,
                               "punctuation": combined["punctuation_mechanics"],
                               "subject_specific_differences": subjects,
                               "strengths_supported_by_signals": ["Range in sentence lengths is directly measured.", "Use of tracked connective and evidence-signaling language is counted."],
                               "possible_revision_checks": ["Check that longer sentences keep each clause easy to follow.", "After introducing an example, make its relevance to the claim explicit."]},
            "writing_style_summary": style_summary,
            "interpretation_note": "Raw counts are direct measurements. Clause, tone, argument, and organization descriptions are transparent proxies, not definitive grammar or quality judgments. Proper nouns and topic terms are separated from style vocabulary. Original sample text remains in data/writing_samples.json."}

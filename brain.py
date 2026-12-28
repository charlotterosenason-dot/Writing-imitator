"""Local Ollama client and prompt helpers; no cloud endpoints or API keys."""
from __future__ import annotations

import json
import re
import urllib.error
import urllib.request

from style_engine import WORD_RE

DEFAULT_URL = "http://127.0.0.1:11434"
DEFAULT_MODEL = "llama3.2:3b"


class OllamaError(RuntimeError):
    pass


def list_models(base_url: str = DEFAULT_URL) -> list[str]:
    try:
        req = urllib.request.Request(base_url.rstrip("/") + "/api/tags")
        with urllib.request.urlopen(req, timeout=3) as response:
            payload = json.loads(response.read().decode("utf-8"))
        return [m.get("name", "") for m in payload.get("models", []) if m.get("name")]
    except (OSError, urllib.error.URLError, json.JSONDecodeError) as exc:
        raise OllamaError("Ollama is unavailable. Start Ollama, then run `ollama pull llama3.2:3b`. "
                          "This app uses only the local Ollama server at 127.0.0.1:11434.") from exc


def generate(prompt: str, model: str = DEFAULT_MODEL, base_url: str = DEFAULT_URL,
             temperature: float = 0.4) -> str:
    body = json.dumps({"model": model, "prompt": prompt, "stream": False,
                       "options": {"temperature": temperature}}).encode()
    req = urllib.request.Request(base_url.rstrip("/") + "/api/generate", data=body,
                                 headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=180) as response:
            result = json.loads(response.read().decode("utf-8"))
        generated = result.get("response", "").strip()
        if not generated:
            raise OllamaError("Ollama returned an empty response. Check that the selected local model is ready, then try again.")
        return generated
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:500]
        raise OllamaError(f"Ollama returned HTTP {exc.code}: {detail}. Check the model name with `ollama list`.") from exc
    except (OSError, urllib.error.URLError, json.JSONDecodeError) as exc:
        raise OllamaError("Could not reach local Ollama. Start Ollama and check its local API.") from exc


def generate_chat(system: str, user: str, model: str = DEFAULT_MODEL,
                  base_url: str = DEFAULT_URL, temperature: float = 0.35) -> str:
    """Send separate system and user messages to the local Ollama chat API."""
    body = json.dumps({"model": model, "messages": [
        {"role": "system", "content": system}, {"role": "user", "content": user}
    ], "stream": False, "options": {"temperature": temperature}}).encode()
    req = urllib.request.Request(base_url.rstrip("/") + "/api/chat", data=body,
                                 headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=180) as response:
            result = json.loads(response.read().decode("utf-8"))
        generated = result.get("message", {}).get("content", "").strip()
        if not generated:
            raise OllamaError("Ollama returned an empty response. Check that the selected local model is ready, then try again.")
        return generated
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:500]
        raise OllamaError(f"Ollama returned HTTP {exc.code}: {detail}. Check the model name with `ollama list`.") from exc
    except (OSError, urllib.error.URLError, json.JSONDecodeError) as exc:
        raise OllamaError("Could not reach local Ollama. Start Ollama and check its local API.") from exc


def _context_categories(context: str) -> set[str]:
    lowered = context.lower()
    categories = set()
    if any(phrase in lowered for phrase in ("ap lang", "ap language", "rhetorical analysis", "english language arts")):
        categories.add("ap language")
    if any(phrase in lowered for phrase in ("literary analysis", "english essay", "english class", "literature", "odyssey", "penelopiad")):
        categories.add("english literature")
    if any(phrase in lowered for phrase in ("ap world", "world history", "historical analysis")):
        categories.add("ap world history")
    if any(phrase in lowered for phrase in ("apush", "ap u.s. history", "ap us history", "u.s. history", "us history")):
        categories.add("ap u.s. history")
    if "history assignment" in lowered or "history class" in lowered:
        categories.update(("ap world history", "ap u.s. history"))
    if any(phrase in lowered for phrase in ("aerospace", "engineering", "technical design", "engineering design", "technical response", "airplane", "aircraft", "wing design", "flight")):
        categories.add("aerospace")
    if any(phrase in lowered for phrase in ("argumentative", "persuasive essay", "argument essay")):
        categories.add("argumentative writing")
    if any(phrase in lowered for phrase in ("memoir", "personal narrative")):
        categories.add("personal narrative")
    return categories


def _category_matches(label: str, categories: set[str]) -> bool:
    lowered = label.lower()
    aliases = {
        "ap language": ("ap language",),
        "english literature": ("english literature",),
        "ap world history": ("ap world history",),
        "ap u.s. history": ("ap u.s. history",),
        "aerospace": ("aerospace", "engineering", "technical"),
        "argumentative writing": ("argumentative writing",),
        "personal narrative": ("personal narrative",),
    }
    return any(alias in lowered for category in categories for alias in aliases.get(category, (category,)))


def style_guidance(profile: dict | None, context: str = "") -> dict:
    """Build an assignment-aware style brief from measurements and sample coverage."""
    if not profile:
        return {"available": False, "message": "No saved writing profile."}
    if not profile.get("sample_count", len(profile.get("individual_profiles", []))):
        return {"available": False, "message": "No saved writing profile."}

    master = profile.get("master_profile", profile)
    sentence = master.get("sentence_construction", {})
    vocab = master.get("vocabulary_and_diction", {})
    tone = master.get("tone_and_voice", {})
    paragraph = master.get("paragraph_organization", {})
    development = master.get("paragraph_development", {})
    reasoning = master.get("argumentation_and_evidence", {})
    paragraph_style = master.get("paragraph_style", profile.get("paragraph_style", {}))
    punctuation = master.get("punctuation", {})
    samples = profile.get("individual_profiles", [])

    categories = _context_categories(context)
    matching = [sample for sample in samples if _category_matches(sample.get("subject_context", ""), categories)] if categories else []
    selection = "matched assignment category" if matching else "master voice only"
    if not matching and re.search(r"\b(essay|paper|draft|composition)\b", context, re.I):
        eligible = [sample for sample in samples if any(label in sample.get("subject_context", "").lower()
                     for label in ("ap language", "english literature", "argumentative writing"))]
        category_counts = {}
        for sample in eligible:
            label = sample.get("subject_context", "").split(" · ")[0]
            category_counts[label] = category_counts.get(label, 0) + 1
        dominant = set(sorted(category_counts, key=lambda label: (-category_counts[label], label))[:2])
        matching = [sample for sample in eligible if sample.get("subject_context", "").split(" · ")[0] in dominant]
        selection = "dominant academic samples; course not confidently identified" if matching else selection

    def pick(sample: dict) -> dict:
        sent = sample.get("sentence_construction", {})
        para = sample.get("paragraph_organization", {})
        sample_tone = sample.get("tone_voice", {})
        sample_reasoning = sample.get("argumentation_reasoning", {})
        sample_vocab = sample.get("vocabulary_diction", {})
        sample_punctuation = sample.get("punctuation_mechanics", {})
        sample_name = sample.get("name", "")
        sample_subject = sample.get("subject_context", "")
        short = sent.get("short_under_12_words", 0) or 0
        middle = sent.get("middle_12_to_24_words", 0) or 0
        long = sent.get("long_25_plus_words", 0) or 0
        evidence = sample_reasoning.get("evidence", {})
        habits = [
            f"Sentence rhythm: mean {sent.get('average_words', 0)} words, range {sent.get('range_words', [0, 0])}; measured bands include {short} short, {middle} middle, and {long} long sentences. Treat this as a mix to echo loosely, not a target quota.",
            f"Paragraph development: mean {para.get('average_words', 0)} words with observed range {para.get('range_words', [0, 0])}; let each idea determine length rather than reproducing the longest paragraph.",
            f"Reasoning signals: {sample_reasoning.get('explanation signal count', 0)} explanation markers, {evidence.get('evidence/interpretation verbs', 0)} evidence/interpretation verbs, {evidence.get('quote/quotation markers', 0)} quote markers, {evidence.get('example markers', 0)} example markers, and {evidence.get('causal markers', 0)} causal markers. Connect provided evidence to its significance when analysis is required.",
            f"Voice signals: {sample_tone.get('analytical_marker_total', 0)} analytical markers, {sample_tone.get('assertive_claim_markers', 0)} assertive markers, {sample_tone.get('first_person_references', 0)} first-person references, and {sample_tone.get('second_person_references', 0)} second-person references. These counts do not establish a fixed tone.",
            f"Diction and organization: style-word diversity {sample_vocab.get('style_vocabulary_unique_word_ratio', 0)}; tracked transitions {sample_vocab.get('transitions', {})}. Use transitions only where the idea needs them; do not reuse the same one mechanically.",
        ]
        return {
            "sample_name": sample_name,
            "subject": sample.get("subject_context", ""),
            "assignment_type": sample.get("assignment_type", "general writing"),
            "sentence_words_mean_median_range": [sent.get("average_words"), sent.get("median_words"), sent.get("range_words")],
            "sentence_length_bands_short_middle_long": [sent.get("short_under_12_words"), sent.get("middle_12_to_24_words"), sent.get("long_25_plus_words")],
            "connective_proxy_count": sent.get("sentence_connective_word_count"),
            "paragraph_words_mean_range": [para.get("average_words"), para.get("range_words")],
            "paragraph_sentence_counts": para.get("sentence_counts", []),
            "paragraph_boundary_confidence": para.get("paragraph_boundary_confidence", "unknown"),
        "essay_structure": sample.get("essay_organization", {}),
            "explanation_signal_count": sample_reasoning.get("explanation signal count"),
            "evidence_signals": sample_reasoning.get("evidence", {}),
            "analytical_and_assertive_signals": [sample_tone.get("analytical_marker_total"), sample_tone.get("assertive_claim_markers")],
            "style_vocabulary_diversity": sample_vocab.get("style_vocabulary_unique_word_ratio"),
            "transition_counts": sample_vocab.get("transitions", {}),
            "punctuation_per_100_words": sample_punctuation.get("per_100_words", {}),
            "measured_comparison": sample.get("difference_from_other_samples", {}).get("note", ""),
            "observed_habits": habits,
        }

    master_vocab = master.get("vocabulary_and_diction", {})
    master_tone = master.get("tone_and_voice", {})
    master_paragraph = master.get("paragraph_organization", {})
    master_reasoning = master.get("argumentation_and_evidence", {})
    return {
        "available": True,
        "sample_count": profile.get("sample_count"),
        "master": {
            "core_voice": master.get("core_voice", ""),
            "sentence_construction": {key: value for key, value in sentence.items() if key != "common_openings"},
            "vocabulary_and_diction": {
                key: master_vocab[key] for key in (
                    "unique_word_ratio", "style_vocabulary_unique_word_ratio", "formal_markers",
                    "contractions", "transitions", "mean_word_characters", "words_over_8_characters",
                    "repeated_style_phrases") if key in master_vocab
            },
            "tracked_academic_rhetorical_verb_count": sum(master_vocab.get("academic_rhetorical_verbs", {}).values()),
            "tone_and_voice": {key: value for key, value in master_tone.items()
                                if key not in {"common_phrases", "sample_excerpts"}},
            "paragraph_organization": {key: value for key, value in master_paragraph.items()
                                       if key not in {"paragraph_openers", "ending_sentence_openers"}},
            "paragraph_development": development,
            "paragraph_style": paragraph_style,
            "essay_organization": {key: value for key, value in master.get("essay_organization", {}).items()
                                   if key != "samples"},
            "argumentation_and_evidence": master_reasoning,
            "punctuation": punctuation,
            "strengths_supported_by_signals": master.get("strengths_supported_by_signals", []),
            "possible_revision_checks": master.get("possible_revision_checks", []),
            "additional_profile_fields": {key: value for key, value in master.items()
                                           if key not in {"core_voice", "sentence_construction", "vocabulary_and_diction",
                                                          "tone_and_voice", "paragraph_organization", "paragraph_development", "argumentation_and_evidence",
                                                          "paragraph_style", "essay_organization", "punctuation",
                                                          "strengths_supported_by_signals", "possible_revision_checks"}},
        },
        "subject_examples": [pick(sample) for sample in matching],
        "selection": selection,
        "subject_sample_count": len(matching),
        "subject_evidence_strength": ("single sample; use cautiously" if len(matching) == 1 else
                                      "limited sample set" if len(matching) == 2 else
                                      "repeated pattern supported" if len(matching) >= 3 else "no subject-specific sample match"),
        "caution": "Counts and clause/tone labels are heuristic evidence. Follow supported patterns only when they fit; never copy topic claims, proper nouns, or sample phrasing.",
    }


_NUMBER_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
                 "seven": 7, "eight": 8, "nine": 9, "ten": 10}


def parse_assignment_requirements(assignment: str) -> dict:
    """Extract explicit output shape constraints; leave unstated structure open."""
    lowered = assignment.lower()
    number = r"(\d+|one|two|three|four|five|six|seven|eight|nine|ten)"
    paragraph_match = re.search(rf"\b{number}\s*[- ]?paragraph(?:s)?\b", lowered)
    if not paragraph_match:
        paragraph_match = re.search(rf"\b{number}\s+paragraphs\b", lowered)
    paragraph_count = None
    if paragraph_match:
        raw = paragraph_match.group(1)
        paragraph_count = int(raw) if raw.isdigit() else _NUMBER_WORDS[raw]

    outline_cue = any(cue in lowered for cue in ("outline", "bullet-point plan", "bullet point plan"))
    outline_negated = bool(re.search(
        r"\b(?:not|don't|do not|never)\b(?:\s+\w+){0,3}\s+\b(?:an?\s+)?outline\b",
        lowered,
    ))
    formats = (
        ("outline", ("outline", "bullet-point plan", "bullet point plan")),
        ("table", ("table", "tabular format")),
        ("letter", ("letter format", "write a letter", "formal letter")),
        ("email", ("email format", "write an email")),
        ("essay", ("essay", "research paper", "position paper")),
        ("short response", ("short response", "short answer", "brief response")),
    )
    output_format = next((label for label, cues in formats
                          if any(cue in lowered for cue in cues)
                          and not (label == "outline" and outline_negated)), "requested deliverable")
    return {
        "output_format": output_format,
        "exact_paragraph_count": paragraph_count,
        "paragraph_count_is_explicit": paragraph_count is not None,
        "title_requested": bool(re.search(r"\b(include|provide|give) (?:it )?a title\b|\bwith a title\b", lowered)),
    }


def select_style_examples(samples: list[dict] | None, profile: dict | None,
                          context: str, max_samples: int = 3, total_char_limit: int = 3000) -> list[dict]:
    """Select local essay arcs plus a body excerpt for supported contexts."""
    if not samples or not profile:
        return []
    guidance = style_guidance(profile, context)
    names = [item.get("sample_name", "") for item in guidance.get("subject_examples", [])]
    essay_context = bool(re.search(r"\b(essay|paper|argument|persuasive|composition)\b", context, re.I))
    if essay_context:
        # Topic-matched archives may be a single unformatted response. Keep it
        # for subject-specific diction, then add reliable academic essay arcs.
        structural = [sample for sample in profile.get("individual_profiles", [])
                      if sample.get("essay_organization", {}).get("eligible")]
        preference = {"ap language": 0, "english literature": 1,
                      "ap world history": 2, "ap u.s. history": 3}
        structural.sort(key=lambda sample: (
            preference.get(sample.get("subject_context", "").split(" · ")[0].lower(), 9),
            abs(sample.get("essay_organization", {}).get("paragraph_count", 0) - 4),
            sample.get("name", ""),
        ))
        for sample in structural:
            candidate = sample.get("name", "")
            if candidate and candidate not in names:
                names.append(candidate)
    if not names:
        return []

    def name_matches(candidate: str, target: str) -> bool:
        a, b = candidate.strip().rstrip(": ").casefold(), target.strip().rstrip(": ").casefold()
        return a == b or a.startswith(b) or b.startswith(a)

    selected = []
    used_chars = 0
    per_sample_budget = max(400, total_char_limit // max(1, min(max_samples, len(names))))
    for target in names:
        source = next((item for item in samples if name_matches(item.get("name", ""), target)), None)
        if not source:
            continue
        paragraphs = [part.strip() for part in re.split(r"\n\s*\n", source.get("text", "")) if part.strip()]
        developed = [part for part in paragraphs if len(WORD_RE.findall(part)) >= 40]
        # Favor a developed body paragraph over a title or a very short opener.
        paragraph = min(developed, key=lambda part: abs(min(len(WORD_RE.findall(part)), 210) - 150)) if developed else ""
        if len(paragraph) > 700:
            sentences = re.split(r"(?<=[.!?])\s+", paragraph)
            paragraph = ""
            for sentence in sentences:
                if len(paragraph) + len(sentence) + 1 > 700:
                    break
                paragraph = (paragraph + " " + sentence).strip()
        remaining = min(per_sample_budget, total_char_limit - used_chars)
        if remaining <= 0:
            break
        structure = (source.get("analysis", {}).get("essay_organization") or {})
        if not paragraph and not structure.get("eligible"):
            continue
        reference_parts = []
        intro = structure.get("introduction", {}).get("final_sentence_candidate", "")
        if intro:
            reference_parts.append(f"INTRODUCTION — final-sentence thesis candidate: {intro[:180]}")
        topic_sentences = structure.get("body", {}).get("topic_sentence_candidates", [])[:3]
        if topic_sentences:
            reference_parts.append("BODY TOPIC SENTENCES IN ORDER:\n" + "\n".join(
                f"{number}. {sentence[:120]}" for number, sentence in enumerate(topic_sentences, 1)))
        closing = structure.get("conclusion", {})
        if closing.get("opening_sentence") or closing.get("final_sentence"):
            reference_parts.append(
                "CONCLUSION — opening: " + closing.get("opening_sentence", "")[:100] +
                "\nCONCLUSION — ending: " + closing.get("final_sentence", "")[:130])
        structural_reference = "\n".join(reference_parts)
        if structural_reference:
            head = f"OBSERVED ESSAY ARC ({structure.get('paragraph_count', 'unknown')} paragraphs):\n{structural_reference}"
            body_label = "\n\nDEVELOPED BODY PARAGRAPH EXCERPT (same sample):\n"
            room_for_body = max(0, remaining - len(head) - len(body_label))
            text = head[:remaining]
            if room_for_body >= 100:
                text = head + body_label + paragraph[:room_for_body]
        else:
            text = paragraph[:remaining]
        selected.append({"sample": source.get("name", target), "subject": _sample_context(source), "text": text})
        used_chars += len(text)
        if len(selected) >= max_samples:
            break
    return selected


def _sample_context(sample: dict) -> str:
    analyzed = sample.get("analysis", {})
    return analyzed.get("subject_context") or sample.get("subject") or "Unclassified"


def _examples_text(examples: list[dict] | None) -> str:
    if not examples:
        return "No sample excerpt selected; use the measured master profile conservatively."
    chunks = []
    for number, example in enumerate(examples, 1):
        chunks.append(f"EXAMPLE {number} — {example.get('sample', 'Writing sample')} ({example.get('subject', 'Unclassified')})\n{example.get('text', '')}")
    return "\n\n".join(chunks)


def writing_prompt(task: str, instructions: str, topic: str, notes: str,
                   draft: str, profile: dict | None, requirements: dict | None = None,
                   sample_examples: list[dict] | None = None) -> str:
    context = " ".join((task, instructions, topic, notes))
    guidance = style_guidance(profile, context)
    profile_text = json.dumps(guidance, ensure_ascii=False, indent=2)
    requirement_text = json.dumps(requirements or parse_assignment_requirements(instructions), ensure_ascii=False, indent=2)
    return f"""You are a local writing assistant. The user owns and reviews the document.

ASSIGNMENT TASK:
{task}

ASSIGNMENT INSTRUCTIONS (source of truth for deliverable and evidence):
{instructions}

REQUESTED OUTPUT SHAPE:
{requirement_text}

USER NOTES AND IDEAS:
{notes or '(no additional notes supplied)'}

CURRENT DRAFT:
{draft or '(no draft supplied)'}

MEASURED STYLE PROFILE (derived from {guidance.get('sample_count', 0)} included local sample(s)):
{profile_text}

SELECTED USER WRITING EXAMPLES — STYLE EVIDENCE ONLY, NOT FACTS OR CONTENT TO REUSE:
{_examples_text(sample_examples)}

PRIORITY AND WRITING METHOD:
1. Fulfill the assignment and its explicit format/count requirements first. If it explicitly requests exactly N paragraphs, return exactly N body paragraphs separated by blank lines. A title does not count as a paragraph.
2. Return the requested deliverable only. Do not add “Working Suggestion,” a preface, revision notes, an explanation of your style process, or a closing self-assessment unless explicitly requested.
3. Use the examples to observe how the writer moves from a point through explanation and interpretation. Do not copy their phrases, facts, claims, names, topics, or paragraph content.
4. Develop each idea with reasoning that fits the task. When useful, state the point, explain why it follows, ground it in supplied material, interpret that material, and connect its significance. Vary this sequence naturally; do not give every paragraph an identical template.
5. Use sentence lengths, clause links, openings, diction, tone, and paragraph scale as tendencies from the selected samples, never quotas. Let the assignment determine technicality and formality. Avoid repetitive transitions and generic essay filler.
6. Use only evidence and facts stated in the assignment, notes, or draft. Never invent research, citations, quotations, statistics, findings, or personal experiences. If evidence is required but missing, place a concise [EVIDENCE NEEDED: specify the missing kind] marker where it belongs.
7. If the assignment asks for an essay or developed response, write a developed document rather than an outline or compressed summary. Do not pad a paragraph with repetitive claims just to make it longer."""


def assignment_messages(assignment: str, notes: str, profile: dict | None,
                        samples: list[dict] | None = None) -> tuple[str, str]:
    """Build a compact system style brief plus a separate assignment/user message."""
    requirements = parse_assignment_requirements(assignment)
    context = " ".join((assignment, notes))
    guidance = style_guidance(profile, context)
    examples = select_style_examples(samples, profile, context)
    master = guidance.get("master", {})
    sentence = master.get("sentence_construction", {})
    vocab = master.get("vocabulary_and_diction", {})
    tone = master.get("tone_and_voice", {})
    paragraph = master.get("paragraph_organization", {})
    development = master.get("paragraph_development", {})
    reasoning = master.get("argumentation_and_evidence", {})
    paragraph_style = master.get("paragraph_style", {})
    essay_organization = master.get("essay_organization", {})
    compact_profile = {
        "included_sample_count": guidance.get("sample_count", 0),
        "core_voice_evidence_note": master.get("core_voice", ""),
        "relevant_sample_count": guidance.get("subject_sample_count", 0),
        "sample_selection": guidance.get("selection", "master voice only"),
        "evidence_strength": guidance.get("subject_evidence_strength", "no subject-specific sample match"),
        "sentence_patterns": {key: sentence[key] for key in (
            "average_words", "median_words", "range_words", "short_under_12_words",
            "middle_12_to_24_words", "long_25_plus_words", "compound_sentence_proxy_count",
            "complex_sentence_proxy_count") if key in sentence},
        "diction_patterns": {key: vocab[key] for key in (
            "style_vocabulary_unique_word_ratio", "mean_word_characters", "formal_markers",
            "contractions", "transitions") if key in vocab},
        "tone_signals": {key: tone[key] for key in (
            "first_person_references", "assertive_claim_markers", "hedging_signals", "emphasis_signals") if key in tone},
        "paragraph_patterns": {key: paragraph[key] for key in (
            "average_words", "median_words", "range_words") if key in paragraph},
        "paragraph_style_profile": paragraph_style,
        "essay_organization_profile": {key: value for key, value in essay_organization.items()
                                       if key not in {"samples", "sample_names"}},
        "requested_paragraph_role_guidance": (
            _paragraph_role_targets(profile, requirements["exact_paragraph_count"])
            if requirements.get("exact_paragraph_count") and requirements.get("output_format") == "essay" else []
        ),
        "paragraph_development_signals": {key: development[key] for key in (
            "mean_sentences_per_paragraph", "paragraphs_with_evidence_and_interpretation",
            "paragraphs_with_interpretation_and_significance") if key in development},
        "argument_and_evidence_signals": {
            key: reasoning[key] for key in (
                "cause_effect_signal_count", "explanation signal count", "evidence", "analytical_signal_counts")
            if key in reasoning
        },
    }
    selected = guidance.get("subject_examples", [])
    compact_profile["relevant_subject_profiles"] = [{
        "sample_name": item.get("sample_name"), "subject": item.get("subject"),
        "assignment_type": item.get("assignment_type"),
        "sentence_words_mean_median_range": item.get("sentence_words_mean_median_range"),
        "paragraph_words_mean_range": item.get("paragraph_words_mean_range"),
        "paragraph_sentence_counts": item.get("paragraph_sentence_counts", []),
        "paragraph_boundary_confidence": item.get("paragraph_boundary_confidence", "unknown"),
        "essay_structure": {
            "paragraph_count": item.get("essay_structure", {}).get("paragraph_count"),
            "body_paragraph_count": item.get("essay_structure", {}).get("body_paragraph_count"),
            "thesis_candidate_at_end_of_introduction": bool(
                item.get("essay_structure", {}).get("introduction", {}).get("final_sentence_candidate")),
        },
        "observed_habits": item.get("observed_habits", [])[:3],
    } for item in selected[:3]]
    system = f"""You write documents for a student using the student's supplied ideas. Follow the assignment first, then the measured style guide.

STYLE GUIDE (local sample evidence; use as flexible tendencies, not quotas):
{json.dumps(compact_profile, ensure_ascii=False, indent=2)}

WRITING RULES:
- Produce the requested deliverable only. Never include a preface, “Working Suggestion,” process notes, revision explanations, or a self-evaluation unless explicitly requested.
- Do not repeat these system instructions or the sample excerpts. Excerpts are style references only; never quote, paraphrase, copy phrases from, or reuse their names, facts, claims, topics, or argument.
- Use a relevant sample's paragraph development and reasoning patterns when the subject match is supported. If only one sample matches, borrow cautiously. If none matches, use the overall profile lightly.
- For an essay, use the selected samples' labeled introduction, ordered body topic sentences, and conclusion as evidence of how an argument unfolds across paragraphs. Build one central thesis after relevant context; when the assignment supports several points, name the points in the thesis and develop them in that same order in the body. Make each body paragraph advance one point, explain its reasoning, and connect it to the thesis. End with a synthesis of what those points establish rather than a repeat of the opening. These are observed patterns, not a mandatory template; fit the structure to the prompt and the user's requested paragraph count.
- Before writing, check privately that each thesis point has a corresponding body paragraph and that the conclusion draws those points together. Do not return the plan or this check.
- Develop ideas through explanation and interpretation. Use evidence only when supplied by the assignment, notes, or draft. Explain its relevance when needed. Do not pad paragraphs or use the same move sequence mechanically.
- Use the reliable paragraph word-count and sentence-count distributions in the profile to guide development. For an essay, do not use a short-response sample as the paragraph-length target; use the reliable essay-pattern distribution and keep natural variation between opening, body, and closing positions. Treat all ranges as observed tendencies, not fixed quotas.
- Vary sentence shape naturally, use transitions only when they express a real relationship, and avoid repeated stock phrases.
- Treat "use only these points" and similar limits as a closed set. Do not fill gaps with common knowledge, broad background claims, what people supposedly believe, scientific mechanisms, studies, health effects, or consequences unless the assignment, notes, or draft supplied them. If a point needs missing support, mark [EVIDENCE NEEDED: ...] instead of writing a plausible claim.
- Never invent research, publication names, statistics, quotations, citations, findings, or personal experiences. If required evidence is missing, put a short [EVIDENCE NEEDED: ...] marker at the relevant point.
- Keep the document clean and ready for the user to edit. If the user requests exactly N paragraphs, return exactly N body paragraphs separated by blank lines; a title is separate and does not count."""
    user = f"""ASSIGNMENT INSTRUCTIONS:
{assignment}

REQUESTED OUTPUT SHAPE:
{json.dumps(requirements, ensure_ascii=False)}

USER NOTES AND IDEAS:
{notes or '(none supplied)'}

STYLE REFERENCE EXCERPTS (do not output these):
{_examples_text(examples)}

ESSAY STRUCTURE TARGET:
If this is an essay, use the references' paragraph roles and sequence to organize one continuous argument. The thesis should forecast only points the body actually develops. Do not treat each body paragraph as an unrelated summary.

Complete the assignment now. Return only the requested document."""
    return system, user


def assignment_prompt(assignment: str, notes: str, profile: dict | None,
                     samples: list[dict] | None = None) -> str:
    """Build a structured draft prompt using assignment-aware local examples."""
    system, user = assignment_messages(assignment, notes, profile, samples)
    return f"SYSTEM MESSAGE:\n{system}\n\nUSER MESSAGE:\n{user}"


def clean_document_output(text: str) -> str:
    """Remove common assistant wrappers while keeping document content intact."""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:markdown|text)?\s*|\s*```$", "", cleaned, flags=re.I).strip()
    cleaned = re.sub(r"^(?:DOCUMENT|ESSAY|DRAFT)\s*:\s*\n?", "", cleaned, count=1, flags=re.I)
    internal_section = re.search(r"(?im)^\s*(?:#{1,3}\s*)?(?:revision choices|revision notes|important revision notes|style notes|why this matches your style|how this matches your writing)\s*:?\s*$", cleaned)
    if internal_section:
        cleaned = cleaned[:internal_section.start()].rstrip()
    blocks = re.split(r"\n\s*\n", cleaned)
    if blocks and re.match(r"^(?:sure[,!]?\s|here(?:'s| is)\b|below is\b|working suggestion\b|i (?:drafted|wrote|created)\b)", blocks[0].strip(), re.I):
        blocks.pop(0)
    return "\n\n".join(blocks).strip()


def _paragraph_blocks(text: str) -> list[str]:
    blocks = [block.strip() for block in re.split(r"\n\s*\n", text.strip()) if block.strip()]
    paragraphs = []
    for index, block in enumerate(blocks):
        if re.match(r"^#{1,6}\s", block):
            continue
        # Treat an unpunctuated, short, title-cased first block as a title.
        # This keeps title + N requested body paragraphs from being diagnosed
        # as N+1 paragraphs or misaligning the paragraph-position targets.
        words = WORD_RE.findall(block)
        title_case_words = [word for word in words if word[:1].isalpha()]
        title_case = bool(title_case_words) and sum(
            word[0].isupper() for word in title_case_words
        ) >= max(2, round(len(title_case_words) * 0.55))
        unpunctuated = not re.search(r"[.!?]\s*$", block)
        if index == 0 and len(words) <= 12 and title_case and unpunctuated and "\n" not in block:
            continue
        paragraphs.append(block)
    return paragraphs


def _paragraph_role_targets(profile: dict | None, count: int) -> list[dict]:
    """Turn reliable sample position statistics into soft length guidance."""
    master = (profile or {}).get("master_profile", profile or {})
    style = master.get("paragraph_style", (profile or {}).get("paragraph_style", {}))
    roles = style.get("role_profiles", {})
    if count < 3 or not style.get("role_sample_count"):
        return []
    sequence = ["opening"] + ["body"] * (count - 2) + ["closing"]
    targets = []
    for index, role in enumerate(sequence, 1):
        measurements = roles.get(role, {})
        word_stats = measurements.get("word_count", {})
        sentence_stats = measurements.get("sentence_count", {})
        typical_words = word_stats.get("median", 0)
        typical_sentences = sentence_stats.get("median", 0)
        targets.append({
            "paragraph_number": index,
            "position": role,
            "typical_words": typical_words,
            "observed_word_range": word_stats.get("range", [0, 0]),
            "typical_sentences": typical_sentences,
            "minimum_developed_words": max(1, round(typical_words * 0.65)) if typical_words else 0,
            "minimum_developed_sentences": max(1, round(typical_sentences * 0.65)) if typical_sentences else 0,
        })
    return targets


def _plan_essay_structure(assignment: str, notes: str, profile: dict | None,
                          examples: list[dict], expected_paragraphs: int | None,
                          model: str, base_url: str) -> dict | None:
    """Ask local Ollama for a source-grounded map before drafting an essay."""
    master = (profile or {}).get("master_profile", profile or {})
    observed = master.get("essay_organization", (profile or {}).get("essay_organization", {}))
    structure_summary = {key: value for key, value in observed.items()
                         if key not in {"samples", "sample_names"}}
    expected_body = expected_paragraphs - 2 if expected_paragraphs and expected_paragraphs >= 3 else None
    system = f"""Create a private essay argument map for a later drafting pass. Use only the assignment and notes. Do not write essay prose.

Observed local essay structure profile:
{json.dumps(structure_summary, ensure_ascii=False)}

Selected structural references (organization evidence only; do not reuse their subject claims or wording):
{_examples_text(examples)}

Return one JSON object with exactly these keys: thesis, paragraphs. The paragraphs array must use role values introduction, body, conclusion. For each body item include point and source_idea, where source_idea is copied verbatim from the assignment or user notes. The introduction should lead from context to the thesis. The thesis should name only the body points. Body points must appear in thesis order. The conclusion should synthesize those points without introducing evidence or new claims.
{f'Use exactly {expected_paragraphs} paragraph roles: one introduction, exactly {expected_body} body roles, and one conclusion.' if expected_body is not None else 'Choose a natural essay length that fits the assignment.'}
If the supplied material cannot support a point, do not invent it; write an evidence-needed note in that point. Return JSON only."""
    user = f"""ASSIGNMENT:
{assignment}

USER NOTES:
{notes or '(none supplied)'}

Make the structure map now. Do not draft the essay."""
    raw = generate_chat(system, user, model=model, base_url=base_url, temperature=0.1).strip()
    raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.I).strip()
    try:
        plan = json.loads(raw)
    except json.JSONDecodeError:
        return None
    if not isinstance(plan, dict):
        return None
    thesis = plan.get("thesis") or plan.get("thesis_guidance")
    if not isinstance(thesis, str) or not isinstance(plan.get("paragraphs"), list):
        return None
    paragraphs = plan["paragraphs"]
    if expected_paragraphs and len(paragraphs) != expected_paragraphs:
        return None
    roles = [item.get("role") for item in paragraphs if isinstance(item, dict)]
    if len(roles) != len(paragraphs) or not roles or roles[0] != "introduction" or roles[-1] != "conclusion":
        return None
    if any(role != "body" for role in roles[1:-1]):
        return None
    source = (assignment + "\n" + notes).casefold()
    if any(not isinstance(item.get("source_idea"), str) or
           item["source_idea"].strip().casefold() not in source for item in paragraphs[1:-1]):
        return None
    return {"thesis": thesis.strip(), "paragraphs": paragraphs}


def _explicit_point_essay_map(assignment: str, expected_paragraphs: int | None) -> dict | None:
    """Map an explicitly bounded user point list to ordered body paragraphs."""
    if not expected_paragraphs or expected_paragraphs < 3:
        return None
    match = re.search(
        r"\buse only (?:these |the supplied )?(?:points|ideas)\s*:\s*(.*?)(?=\.\s*(?:do not|don't|develop|write|return|avoid)\b|$)",
        assignment, flags=re.I | re.S,
    )
    if not match:
        return None
    points = [part.strip(" \t\r\n-*•.") for part in re.split(r"\s*;\s*|\n+", match.group(1)) if part.strip(" \t\r\n-*•.")]
    body_count = expected_paragraphs - 2
    if len(points) < body_count:
        return None
    grouped = []
    offset = 0
    for index in range(body_count):
        remaining_points = len(points) - offset
        remaining_slots = body_count - index
        take = (remaining_points + remaining_slots - 1) // remaining_slots
        ideas = points[offset:offset + take]
        offset += take
        joined = "; ".join(ideas)
        grouped.append({"role": "body", "point": joined, "source_idea": joined})
    claim_match = re.search(r"\bwhether\s+(the claim that\s+.+?)\s+can be supported\b", assignment, re.I)
    thesis = None
    if claim_match and re.search(r"no verified (?:research|evidence)|no .* evidence is supplied", assignment, re.I):
        claim = claim_match.group(1).strip()
        thesis = (f"The supplied information does not establish whether {claim} can be supported; a responsible assessment "
                  "requires evidence for health claims, distinguishes claims from evidence, and limits conclusions to what sources support.")
    return {
        **({"thesis": thesis} if thesis else {
            "thesis_guidance": "End the introduction with a direct answer to the assignment that forecasts the ordered supplied points below; do not add an unsupported fact or claim."
        }),
        "paragraphs": ([{"role": "introduction", "purpose": "Give only prompt-supported context and lead to the thesis."}] +
                       grouped +
                       [{"role": "conclusion", "purpose": "Synthesize the mapped points without adding evidence or a new claim."}]),
        "map_source": "explicit supplied point list",
    }


def _paragraph_length_status(document: str, targets: list[dict]) -> dict:
    paragraphs = _paragraph_blocks(document)
    if not targets or len(paragraphs) != len(targets):
        return {"satisfied": True, "paragraphs": [], "short_positions": []}
    records = []
    for paragraph, target in zip(paragraphs, targets):
        words = len(WORD_RE.findall(paragraph))
        sentences = len(re.findall(r"[.!?]+[\"'’”)]*(?=\s+|$)", paragraph))
        records.append({"words": words, "sentences": sentences,
                        "minimum_words": target["minimum_developed_words"],
                        "minimum_sentences": target["minimum_developed_sentences"],
                        "position": target["position"]})
    short = [record["position"] for record in records
             if record["words"] < record["minimum_words"] or record["sentences"] < record["minimum_sentences"]]
    return {"satisfied": not short, "paragraphs": records, "short_positions": short}


def generate_assignment_response(assignment: str, notes: str, profile: dict | None,
                                 samples: list[dict] | None = None,
                                 model: str = DEFAULT_MODEL, base_url: str = DEFAULT_URL) -> dict:
    """Generate a clean document and repair explicit paragraph-count misses once."""
    system, user = assignment_messages(assignment, notes, profile, samples)
    examples = select_style_examples(samples, profile, " ".join((assignment, notes)))
    requirements = parse_assignment_requirements(assignment)
    expected = requirements.get("exact_paragraph_count")
    essay_request = requirements.get("output_format") == "essay"
    essay_plan = _explicit_point_essay_map(assignment, expected) if essay_request else None
    if essay_request and essay_plan is None:
        essay_plan = _plan_essay_structure(assignment, notes, profile, examples, expected, model, base_url)
    if essay_plan:
        user += "\n\nVALIDATED ESSAY MAP — use its thesis as the central claim (or follow its thesis guidance) and keep its body-point order; do not output this map:\n" + json.dumps(essay_plan, ensure_ascii=False)
    prompt = f"SYSTEM MESSAGE:\n{system}\n\nUSER MESSAGE:\n{user}"
    result = clean_document_output(generate_chat(system, user, model=model, base_url=base_url))
    targets = (_paragraph_role_targets(profile, expected)
               if expected and requirements.get("output_format") == "essay" else [])
    length_status = _paragraph_length_status(result, targets)
    repaired = False
    length_repaired = False
    count_missed = bool(expected and len(_paragraph_blocks(result)) != expected)
    needs_development = bool(expected and targets and not length_status["satisfied"])
    if count_missed or needs_development:
        repair_reasons = []
        if count_missed:
            repair_reasons.append(f"It has {len(_paragraph_blocks(result))} paragraphs but must have exactly {expected}.")
        if needs_development:
            repair_reasons.append("Some paragraphs are materially shorter or less developed than the user's measured essay patterns.")
        target_text = json.dumps(targets, ensure_ascii=False)
        repair_request = f"""Revise the complete draft to meet the structure and paragraph-development guidance.
PROBLEMS TO FIX: {' '.join(repair_reasons)}
ASSIGNMENT:
{assignment}
USER NOTES:
{notes or '(none supplied)'}
REQUIRED COUNT: exactly {expected} body paragraphs, separated by blank lines. A title is separate and does not count.
MEASURED PARAGRAPH POSITION GUIDANCE: {target_text}
STYLE AND ESSAY STRUCTURE REFERENCES (organization only; do not reuse sample content):
{_examples_text(examples)}
VALIDATED ESSAY MAP (use its thesis as the central claim when supplied, otherwise follow its thesis guidance; keep body-point order): {json.dumps(essay_plan, ensure_ascii=False) if essay_plan else '(not available; use the assignment and measured profile)'}
Keep one central thesis. Make the body paragraphs develop its points in order, and have the conclusion synthesize those points. Use the typical word and sentence counts as a development guide and retain natural variation. Expand with reasoning that follows from supplied ideas, not repeated claims or invented facts. If the supplied material cannot support a profile-typical length, prioritize accuracy and clarity.
CURRENT RESPONSE:
{result}
Return only the complete requested document. Preserve useful reasoning, develop each paragraph without filler, and do not introduce facts, sources, quotations, or claims not supplied. Do not add a preface or revision notes."""
        candidate = clean_document_output(generate_chat(system, repair_request, model=model, base_url=base_url, temperature=0.2))
        candidate_count_ok = not expected or len(_paragraph_blocks(candidate)) == expected
        candidate_length_status = _paragraph_length_status(candidate, targets)
        if candidate_count_ok and (not needs_development or candidate_length_status["satisfied"] or
                                   sum(item["words"] for item in candidate_length_status["paragraphs"]) >
                                   sum(item["words"] for item in length_status["paragraphs"])):
            result = candidate
            repaired = count_missed
            length_repaired = needs_development
    actual = len(_paragraph_blocks(result))
    length_status = _paragraph_length_status(result, targets)
    return {"document": result, "expected_paragraph_count": expected,
            "actual_paragraph_count": actual, "structure_repaired": repaired,
            "structure_satisfied": expected is None or actual == expected,
            "style_length_repaired": length_repaired,
            "style_length_satisfied": length_status["satisfied"],
            "paragraph_length_diagnostics": length_status,
            "essay_plan_attempted": essay_request, "essay_plan_included": bool(essay_plan), "prompt": prompt}


_ORDINALS = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5,
             "sixth": 6, "seventh": 7, "eighth": 8, "ninth": 9, "tenth": 10}


def preserve_scoped_paragraphs(original: str, proposed: str, instruction: str) -> str | None:
    """Apply a single-paragraph-only model edit without accepting collateral changes."""
    lowered = instruction.lower()
    scoped = (bool(re.search(r"\bparagraph\s+(?:\d+|first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth)\b.{0,50}\bonly\b", lowered))
              or bool(re.search(r"\b(?:\d+|first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth)\s+paragraph\b.{0,30}\bonly\b", lowered))
              or bool(re.search(r"\bonly\b.{0,30}\bparagraph\s+(?:\d+|first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth)\b", lowered))
              or bool(re.search(r"\bevery other paragraphs? exactly unchanged\b", lowered))
              or "leave every other paragraph" in lowered)
    if not scoped:
        return proposed
    match = re.search(r"\bparagraph\s+(\d+|first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth)\b|\b(\d+|first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth)\s+paragraph\b", lowered)
    if not match:
        return None
    value = next(group for group in match.groups() if group)
    target = int(value) if value.isdigit() else _ORDINALS[value]
    original_parts = re.split(r"(\n[ \t]*\n+)", original.strip())
    proposed_parts = re.split(r"(\n[ \t]*\n+)", proposed.strip())
    original_blocks = original_parts[::2]
    proposed_blocks = proposed_parts[::2]
    if target < 1 or target > len(original_blocks) or len(original_blocks) != len(proposed_blocks):
        return None
    original_parts[2 * (target - 1)] = proposed_blocks[target - 1]
    return "".join(original_parts)


def scoped_paragraph_target(instruction: str) -> int | None:
    """Return a 1-based paragraph target for explicit paragraph-only requests."""
    lowered = instruction.lower()
    number = r"\d+|one|two|three|four|five|six|seven|eight|nine|ten|first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth"
    scoped = (bool(re.search(rf"\bparagraph\s+(?:{number})\b.{{0,50}}\bonly\b", lowered))
              or bool(re.search(rf"\b(?:{number})\s+paragraph\b.{{0,30}}\bonly\b", lowered))
              or bool(re.search(rf"\bonly\b.{{0,30}}\bparagraph\s+(?:{number})\b", lowered)))
    if not scoped:
        return None
    match = re.search(rf"\bparagraph\s+({number})\b|\b({number})\s+paragraph\b", lowered)
    if not match:
        return None
    value = next(group for group in match.groups() if group)
    return int(value) if value.isdigit() else _ORDINALS.get(value, _NUMBER_WORDS.get(value))


def splice_scoped_paragraph(document: str, replacement: str, target: int) -> str | None:
    """Replace one paragraph while retaining every other character exactly."""
    parts = re.split(r"(\n[ \t]*\n+)", document.strip())
    blocks = parts[::2]
    if target < 1 or target > len(blocks):
        return None
    candidates = _paragraph_blocks(replacement)
    if len(candidates) == len(blocks):
        replacement = candidates[target - 1]
    elif len(candidates) == 1:
        replacement = candidates[0]
    else:
        return None
    replacement = replacement.strip()
    if replacement == blocks[target - 1].strip():
        return None
    parts[2 * (target - 1)] = replacement
    return "".join(parts)


def scoped_revision_messages(document: str, target: int, assignment: str, notes: str,
                             instruction: str, profile: dict | None,
                             samples: list[dict] | None = None) -> tuple[str, str]:
    """Ask the model for only the target paragraph, avoiding full-document regeneration."""
    blocks = _paragraph_blocks(document)
    if target < 1 or target > len(blocks):
        raise ValueError("Requested paragraph is outside the current document.")
    context = " ".join((assignment, notes, instruction))
    guidance = style_guidance(profile, context)
    master = guidance.get("master", {})
    sentence = master.get("sentence_construction", {})
    paragraph = master.get("paragraph_organization", {})
    development = master.get("paragraph_development", {})
    matched = guidance.get("subject_examples", [])
    style_brief = {
        "included_samples": guidance.get("sample_count", 0),
        "subject_match_count": len(matched),
        "subject_match_strength": guidance.get("subject_evidence_strength"),
        "sentence_length_mean_median_range": [sentence.get("average_words"), sentence.get("median_words"), sentence.get("range_words")],
        "sentence_length_mix": [sentence.get("short_under_12_words"), sentence.get("middle_12_to_24_words"), sentence.get("long_25_plus_words")],
        "paragraph_words_mean_median_range": [paragraph.get("average_words"), paragraph.get("median_words"), paragraph.get("range_words")],
        "paragraph_development_signals": {
            key: development.get(key) for key in (
                "mean_sentences_per_paragraph", "paragraphs_with_evidence_and_interpretation",
                "paragraphs_with_interpretation_and_significance")
        },
        "subject_assignment_types": [item.get("assignment_type") for item in matched[:2]],
    }
    system = f"""Revise only one existing paragraph for a student. The assignment is the source of truth.

MEASURED STYLE SIGNALS (heuristic counts; use lightly):
{json.dumps(style_brief, ensure_ascii=False)}

Use natural sentence variation and develop the paragraph's reasoning. Do not mechanically imitate length or transitions. Use only facts and ideas present in the supplied assignment, notes, or target paragraph. Do not add evidence, facts, claims, quotations, statistics, or personal experience. Return exactly one revised paragraph with no label, preface, markdown fence, or revision explanation."""
    user = f"""ASSIGNMENT:
{assignment}

USER NOTES:
{notes or '(none supplied)'}

REQUEST:
{instruction}

EXISTING PARAGRAPH {target}:
{blocks[target - 1]}

Return only the replacement for this paragraph."""
    return system, user


def revision_prompt(assignment: str, notes: str, document: str, messages: list[dict],
                    instruction: str, profile: dict | None,
                    samples: list[dict] | None = None) -> str:
    recent = messages[-12:]
    transcript = "\n".join(f"{item.get('role', 'user').upper()}: {item.get('content', '')}" for item in recent)
    context = " ".join((assignment, notes, instruction))
    base = style_guidance(profile, context)
    examples = select_style_examples(samples, profile, context)
    return f"""You are revising an existing working document with the user. Use the assignment and conversation below as context.
ASSIGNMENT AND INSTRUCTIONS:
{assignment}
USER NOTES:
{notes or '(none supplied)'}
CURRENT EDITABLE DOCUMENT:
{document}
RECENT CONVERSATION:
{transcript}
LATEST USER REQUEST:
{instruction}
MEASURED STYLE GUIDANCE:
{json.dumps(base, ensure_ascii=False, indent=2)}
RELEVANT USER STYLE EXAMPLES (style only; do not reuse their subject matter or wording):
{_examples_text(examples)}

Preserve the user's existing ideas and wording outside the requested scope. Do not add facts, evidence, claims, or personal experience that the user did not supply. Rewrite the requested material substantively when asked; do not merely append sentences. Use relevant style examples to improve reasoning flow and sentence choices without copying their content or phrases. Avoid generic filler, repeated stock transitions, and identical paragraph templates. For a small, clearly scoped edit, return the revised full document and mark it APPLY_SMALL. For a request that rewrites a whole document or substantially changes its argument or structure, mark it PROPOSE_MAJOR so the user can approve it before replacement. If scope is uncertain, choose PROPOSE_MAJOR.
Return exactly these labels, each on its own line:
DECISION: APPLY_SMALL or PROPOSE_MAJOR
RATIONALE: one short explanation
DOCUMENT:
the complete proposed document"""


def revision_requires_approval(instruction: str) -> bool:
    lowered = " ".join(instruction.lower().split())
    major_phrases = (
        "entire document", "whole document", "entire essay", "whole essay", "entire response", "whole response",
        "rewrite all paragraphs", "restructure the entire", "restructure the whole", "reorganize the entire",
        "change the overall structure", "rewrite the whole", "major rewrite", "rewrite everything",
    )
    return any(phrase in lowered for phrase in major_phrases)


def parse_revision_response(response: str, force_approval: bool = False) -> dict:
    """Parse the revision envelope; malformed output defaults to approval review."""
    decision = "PROPOSE_MAJOR"
    rationale = "The model response needs review before it can replace the document."
    document = response.strip()
    lines = response.splitlines()
    for index, line in enumerate(lines):
        if line.strip().startswith("DECISION:"):
            value = line.partition(":")[2].strip().upper()
            if value == "APPLY_SMALL":
                decision = value
            break
    if force_approval:
        decision = "PROPOSE_MAJOR"
    for index, line in enumerate(lines):
        if line.strip().startswith("RATIONALE:"):
            rationale = line.partition(":")[2].strip()
            break
    for index, line in enumerate(lines):
        if line.strip() == "DOCUMENT:":
            document = "\n".join(lines[index + 1:]).strip()
            break
    return {"decision": decision, "rationale": rationale, "document": document, "raw": response}

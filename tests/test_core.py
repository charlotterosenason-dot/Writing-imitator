import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from brain import (OllamaError, assignment_prompt, generate, generate_chat, assignment_messages, parse_revision_response,
                   clean_document_output, generate_assignment_response, parse_assignment_requirements,
                   preserve_scoped_paragraphs, revision_prompt, revision_requires_approval,
                   scoped_paragraph_target, scoped_revision_messages, splice_scoped_paragraph,
                   style_guidance, writing_prompt)
from document_engine import extract_text
from evaluation import evaluate
from memory import (append_samples, delete_sample, load_profile, load_samples, load_workspace,
                    rebuild_library, reset_writing_profile, save_profile, save_samples,
                    reset_workspace, save_workspace, update_sample)
from style_engine import analyze_samples, canonical_sample_title, split_labeled_samples, _sentences


class CoreTests(unittest.TestCase):
    def test_style_analysis_has_statistics_and_excerpts(self):
        profile = analyze_samples([("sample.txt", "I write clearly. This is another sentence!\n\nA second paragraph follows.")])
        self.assertEqual(profile["sample_count"], 1)
        self.assertEqual(profile["sentence_count"], 3)
        self.assertEqual(profile["schema_version"], 6)
        self.assertEqual(profile["excerpts"][0]["source"], "sample.txt")
        self.assertEqual(profile["individual_profiles"][0]["paragraph_development"]["mean_sentences_per_paragraph"], 1.5)

    def test_paragraph_development_counts_cooccurring_reasoning_signals(self):
        text = ("The main claim is that careful planning matters. For example, the supplied map shows the route. "
                "This suggests the decision was deliberate because the route avoids danger. This matters because the group reaches its goal.\n\n"
                "A second point explains the effect.")
        profile = analyze_samples([("Sample", text)])
        development = profile["individual_profiles"][0]["paragraph_development"]
        self.assertEqual(development["paragraphs_with_evidence_and_interpretation"], 1)
        self.assertEqual(development["paragraphs_with_interpretation_and_significance"], 1)
        self.assertEqual(development["paragraph_sentence_counts"], [4, 1])

    def test_essay_organization_records_thesis_body_order_and_conclusion(self):
        sample = (
            "The topic begins with relevant context. The essay's main claim is that two causes explain the change.\n\n"
            "The first cause is a shift in policy. This paragraph explains why that point matters.\n\n"
            "A second cause is the change in public response. The example clarifies how it supports the claim.\n\n"
            "Together these causes explain the change. The conclusion connects them to the broader result."
        )
        profile = analyze_samples([("SAMPLE 1 AP LANG ESSAY", sample)])
        structure = profile["individual_profiles"][0]["essay_organization"]
        self.assertTrue(structure["eligible"])
        self.assertEqual(structure["paragraph_count"], 4)
        self.assertEqual(structure["body_paragraph_count"], 2)
        self.assertEqual(structure["introduction"]["final_sentence_candidate"], "The essay's main claim is that two causes explain the change.")
        self.assertEqual(len(structure["body"]["topic_sentence_candidates"]), 2)
        self.assertIn("broader result", structure["conclusion"]["final_sentence"])
        self.assertEqual(profile["essay_organization"]["paragraph_count_distribution"], {"4": 1})

    def test_sample_subject_and_assignment_types_are_inferred_conservatively(self):
        profile = analyze_samples([
            ("Sample 6 APUSH FOOD", "The policy affected farmers."),
            ("Sample 7 ODYSSEY HONORS ENGLISH ESSAY", "The speaker explains the choice."),
            ("Sample 9 ARGUMENATIVE FOOD", "This claim has a reason."),
        ])
        subjects = [sample["subject_context"] for sample in profile["individual_profiles"]]
        kinds = [sample["assignment_type"] for sample in profile["individual_profiles"]]
        self.assertIn("AP U.S. History", subjects[0])
        self.assertIn("English literature", subjects[1])
        self.assertIn("Argumentative writing", subjects[2])
        self.assertEqual(kinds, ["historical explanation or argument", "literary or academic analysis", "argumentative essay"])

    def test_profile_round_trip(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "profile.json"
            save_profile({"a": 1}, path)
            self.assertEqual(load_profile(path), {"a": 1})
            self.assertEqual(json.loads(path.read_text()), {"a": 1})

    def test_extract_txt(self):
        self.assertEqual(extract_text("notes.TXT", b"Hello writing."), "Hello writing.")

    def test_evaluation_reports_coverage(self):
        report = evaluate("This response explains the main idea.\n\nIt gives an example.", "Explain the main idea; Give an example")
        self.assertEqual(len(report["requirement_coverage"]), 2)
        self.assertEqual(sum(r["evidence"] for r in report["requirement_coverage"]), 2)

    def test_prompt_has_review_and_profile_context(self):
        prompt = writing_prompt("outline", "instructions", "topic", "notes", "", {"tone": "direct"})
        self.assertIn("Return the requested deliverable only", prompt)
        self.assertIn("No saved writing profile", prompt)
        guided = writing_prompt("revise", "prompt", "history", "my claim", "draft", {
            "master_profile": {"tone": "measured"}, "writing_style_summary": "Sample-based summary",
            "subject_variations": {"AP World History": ["sample"]}, "individual_profiles": [{"text": "not sent"}]})
        self.assertIn('"tone": "measured"', guided)
        self.assertNotIn("Sample-based summary", guided)
        self.assertNotIn("individual_profiles", guided)

    def test_style_guidance_is_concrete_and_excludes_sample_content(self):
        profile = analyze_samples([
            ("SAMPLE 1 AP LANG ESSAY", "Myrtle makes a claim. This example shows why the claim matters.\n\nA second paragraph explains the reason.") ,
            ("SAMPLE 3 AEROSPACE RESPONSE:", "The design reduces drag because the surface is smooth.")
        ])
        guidance = style_guidance(profile, "AP Lang literary analysis")
        self.assertEqual(guidance["selection"], "matched assignment category")
        self.assertEqual(len(guidance["subject_examples"]), 1)
        serialized = json.dumps(guidance)
        self.assertIn("sentence_words_mean_median_range", serialized)
        self.assertIn("paragraph_words_mean_range", serialized)
        self.assertIn("evidence_signals", serialized)
        self.assertNotIn("Myrtle", serialized)
        self.assertNotIn("sample prose", serialized.lower())
        prompt = writing_prompt("Develop a draft from my notes", "Analyze the text", "AP Lang", "my idea", "", profile)
        self.assertIn("Use the examples to observe how the writer moves", prompt)
        self.assertIn("Do not copy their phrases, facts, claims, names, topics, or paragraph content", prompt)
        self.assertIn('"selection": "matched assignment category"', prompt)
        self.assertEqual(guidance["subject_evidence_strength"], "single sample; use cautiously")

    def test_labeled_paste_splits_and_preserves_sample_bodies(self):
        pasted = "SAMPLE 1 AP LANG ESSAY\nMyrtle makes a claim.\n\nSAMPLE 2 AP WORLD ESSAY\nTom supports it with evidence!\n\nSAMPLE 3 AEROSPACE RESPONSE\nA design works.\n\nSAMPLE 4 AP LANG RESPONSE\nAlbright concludes."
        samples = split_labeled_samples(pasted)
        self.assertEqual(len(samples), 4)
        self.assertEqual(samples[0][1], "Myrtle makes a claim.")
        self.assertEqual(samples[3][1], "Albright concludes.")
        profile = analyze_samples(samples)
        self.assertEqual(profile["sample_count"], 4)
        self.assertEqual(len(profile["individual_profiles"]), 4)
        self.assertIn("Aerospace", profile["subject_variations"])

    def test_paragraph_and_sentence_statistics_exclude_labeled_headings(self):
        profile = analyze_samples(split_labeled_samples("SAMPLE 1 AP LANG ESSAY\nDr. Smith argues clearly. It works!\n\nA new paragraph follows."))
        sample = profile["individual_profiles"][0]
        self.assertEqual(sample["sentence_count"], 3)
        self.assertEqual(sample["paragraph_count"], 2)
        self.assertEqual(sample["sentence_length_range"], [2, 4])

    def test_single_newline_essay_paragraphs_are_detected_with_boundary_confidence(self):
        text = (
            "The first paragraph introduces the claim and explains why the design choice matters to the larger question. "
            "A second sentence develops that point with a specific reason and a consequence.\n"
            "The body paragraph then considers another part of the design and connects it to the same central argument. "
            "Its explanation adds a reason rather than repeating the original claim.\n"
            "The final paragraph returns to the main idea and explains what the earlier reasoning shows overall. "
            "It closes by making the significance clear without adding a new topic."
        )
        profile = analyze_samples([("Sample Essay", text)])
        sample = profile["individual_profiles"][0]
        self.assertEqual(sample["paragraph_count"], 3)
        self.assertEqual(sample["paragraph_organization"]["paragraph_boundary_method"], "single-line-break paragraph separators")
        self.assertEqual(sample["paragraph_organization"]["paragraph_boundary_confidence"], "medium")
        self.assertEqual(profile["paragraph_style"]["role_profiles"]["opening"]["paragraph_count"], 1)
        self.assertEqual(profile["paragraph_style"]["role_profiles"]["body"]["paragraph_count"], 1)
        self.assertEqual(profile["paragraph_style"]["role_profiles"]["closing"]["paragraph_count"], 1)

    def test_continuous_sample_does_not_claim_paragraph_boundaries(self):
        text = "A continuous text block has many words but does not show where its original paragraph breaks occurred. " * 4
        profile = analyze_samples([("Unformatted sample", text)])
        sample = profile["individual_profiles"][0]
        self.assertEqual(sample["paragraph_organization"]["paragraph_boundary_confidence"], "unknown")
        self.assertEqual(profile["paragraph_style"]["paragraphs_measured"], 0)
        self.assertIn("Unformatted sample", profile["paragraph_style"]["samples_with_unknown_paragraph_boundaries"])

    def test_title_plus_single_body_paragraph_has_explicit_boundary(self):
        profile = analyze_samples([("SAMPLE 3 AEROSPACE RESPONSE", "The design response\n\nBalanced wings reduce wobble and help the plane travel straighter. This connects the design choice to its result.")])
        sample = profile["individual_profiles"][0]
        self.assertEqual(sample["paragraph_count"], 1)
        self.assertEqual(sample["paragraph_organization"]["paragraph_boundary_confidence"], "high")
        self.assertEqual(sample["paragraph_organization"]["word_counts"], [18])

    def test_title_with_historical_abbreviation_is_not_counted_as_a_paragraph(self):
        profile = analyze_samples([("AP World", "East Asian Dynasties, 600–1450 C.E.\n\nDuring this period, societies changed through trade and political development. This affected the region.")])
        sample = profile["individual_profiles"][0]
        self.assertEqual(sample["paragraph_count"], 1)
        self.assertEqual(sample["paragraph_organization"]["word_counts"], [14])

    def test_sample_archive_appends_without_replacing_existing(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "samples.json"
            append_samples([{"name": "one", "text": "Original exact text."}], path)
            append_samples([{"name": "two", "text": "Additional exact text."}], path)
            self.assertEqual([x["text"] for x in load_samples(path)], ["Original exact text.", "Additional exact text."])

    def test_reset_removes_only_profile_and_sample_archive(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            profile_path, samples_path = root / "data" / "style_profile.json", root / "data" / "writing_samples.json"
            unrelated = root / "draft.txt"
            save_profile({"sample_count": 1}, profile_path)
            append_samples([{"name": "old", "text": "old writing"}], samples_path)
            unrelated.write_text("keep this", encoding="utf-8")
            reset_writing_profile(profile_path, samples_path)
            self.assertIsNone(load_profile(profile_path))
            self.assertEqual(load_samples(samples_path), [])
            self.assertTrue(unrelated.exists())

    def test_four_new_samples_remain_four_after_reset(self):
        with tempfile.TemporaryDirectory() as folder:
            archive = Path(folder) / "writing_samples.json"
            fresh = split_labeled_samples("SAMPLE 1 AP LANG ESSAY\nOne point.\n\nSAMPLE 2 AP WORLD ESSAY\nTwo points.\n\nSAMPLE 3 AEROSPACE RESPONSE\nThree points.\n\nSAMPLE 4 AP LANG RESPONSE\nFour points.")
            append_samples([{"name": n, "text": t} for n, t in fresh], archive)
            profile = analyze_samples([(x["name"], x["text"]) for x in load_samples(archive)])
            self.assertEqual(profile["sample_count"], 4)
            self.assertEqual([x["name"] for x in profile["individual_profiles"]], [
                "SAMPLE 1 AP LANG ESSAY", "SAMPLE 2 AP WORLD ESSAY",
                "SAMPLE 3 AEROSPACE RESPONSE:", "SAMPLE 4 AP LANG RESPONSE ANOTHER ONE:"])
            self.assertGreaterEqual(len(profile["writing_style_summary"].split()), 300)
            self.assertLessEqual(len(profile["writing_style_summary"].split()), 500)
            self.assertEqual(canonical_sample_title("SAMPLE 4 AP LANG RESPONSE"), "SAMPLE 4 AP LANG RESPONSE ANOTHER ONE:")

    def test_style_terms_exclude_names_and_history_terms(self):
        profile = analyze_samples([("SAMPLE 1 AP LANG ESSAY", "Tom and Myrtle discuss social class. Tom argues this clearly. Myrtle’s argument supports this claim.")])
        sample = profile["individual_profiles"][0]
        style_words = {x["word"] for x in sample["vocabulary_diction"]["repeated_style_terms"]}
        self.assertNotIn("tom", style_words)
        self.assertNotIn("myrtle", style_words)
        self.assertNotIn("myrtle’s", style_words)
        self.assertNotIn("class", style_words)
        topic_words = {x["term"].lower() for x in sample["vocabulary_diction"]["topic_terms_and_proper_nouns"]}
        self.assertIn("tom", topic_words)
        self.assertIn("class", topic_words)

    def test_sentence_detection_keeps_ce_abbreviation_with_prior_sentence(self):
        sentences = _sentences("During 600–1450 C.E. There were several dynasties. Dr. Li explains one.")
        self.assertEqual(len(sentences), 3)

    def test_library_add_exclude_reinclude_and_delete_rebuild_master(self):
        original = [
            {"name": "SAMPLE 1 AP LANG ESSAY", "text": "Original exact first sample.", "included_in_profile": True},
            {"name": "SAMPLE 2 AP WORLD ESSAY", "text": "Original exact second sample.", "included_in_profile": True},
        ]
        archive = original + [{"name": "Sample 5", "text": "The design reduces drag because the surface is smooth.", "subject": "Aerospace / Engineering", "included_in_profile": True}]
        archive, profile = rebuild_library(archive)
        self.assertEqual(profile["sample_count"], 3)
        self.assertEqual(profile["all_sample_count"], 3)
        self.assertIn("cross_sample_patterns", profile["master_profile"])
        self.assertIn("sample_balanced_statistics", profile["master_profile"])
        self.assertIn("subject_statistics", profile["master_profile"])
        self.assertTrue(archive[2].get("analysis"))
        self.assertIsNotNone(archive[2].get("analyzed_at"))
        self.assertEqual(archive[2]["text"], "The design reduces drag because the surface is smooth.")
        archive[0]["included_in_profile"] = False
        archive, excluded_profile = rebuild_library(archive)
        self.assertEqual(excluded_profile["sample_count"], 2)
        self.assertEqual(excluded_profile["excluded_sample_count"], 1)
        self.assertTrue(archive[0]["analysis"])
        archive[0]["included_in_profile"] = True
        archive, included_profile = rebuild_library(archive)
        self.assertEqual(included_profile["sample_count"], 3)
        self.assertEqual([x["text"] for x in archive[:2]], [x["text"] for x in original])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "samples.json"
            archive[2]["sample_id"] = "fifth"
            save_samples(archive, path)
            changed = update_sample("fifth", {"included_in_profile": False}, path)
            self.assertFalse(changed[2]["included_in_profile"])
            deleted = delete_sample("fifth", path)
            self.assertEqual(len(deleted), 2)
            self.assertTrue(all(x["text"].startswith("Original exact") for x in deleted))

    def test_subject_matching_is_conservative_for_general_technology_prompt(self):
        profile = analyze_samples([
            ("SAMPLE 1 AP LANG ESSAY", "This literary interpretation explains the evidence."),
            ("SAMPLE 3 AEROSPACE RESPONSE:", "The design reduces drag because the surface is smooth.", "Aerospace / Engineering")
        ])
        generic = style_guidance(profile, "Design a technology solution and explain how it works")
        self.assertEqual(generic["selection"], "master voice only")
        self.assertEqual(generic["subject_examples"], [])
        literary = style_guidance(profile, "AP Lang rhetorical analysis")
        self.assertEqual(len(literary["subject_examples"]), 1)
        self.assertIn("AP Language", literary["subject_examples"][0]["subject"])

    def test_assignment_prompt_works_without_notes_and_revision_context_is_persistent(self):
        profile = analyze_samples([("Sample 5", "I explain the reason. Then I connect it to an example.", "Aerospace / Engineering")])
        prompt = assignment_prompt("Explain the design trade-offs.", "", profile)
        self.assertIn("ASSIGNMENT INSTRUCTIONS:\nExplain the design trade-offs.", prompt)
        self.assertIn("USER NOTES AND IDEAS:\n(none supplied)", prompt)
        prior = [{"role": "user", "content": "Keep the claim."}, {"role": "assistant", "content": "I will preserve it."}]
        revision = revision_prompt("Prompt", "Idea", "Current draft", prior, "Develop paragraph two", profile)
        self.assertIn("CURRENT EDITABLE DOCUMENT:\nCurrent draft", revision)
        self.assertIn("USER: Keep the claim.", revision)
        self.assertIn("Develop paragraph two", revision)
        parsed = parse_revision_response("DECISION: APPLY_SMALL\nRATIONALE: Clarified one point.\nDOCUMENT:\nEdited draft")
        self.assertEqual(parsed["decision"], "APPLY_SMALL")
        self.assertEqual(parsed["document"], "Edited draft")
        self.assertEqual(parse_revision_response("unstructured model response")["decision"], "PROPOSE_MAJOR")
        self.assertTrue(revision_requires_approval("Please restructure the entire document as one paragraph."))
        self.assertFalse(revision_requires_approval("Make one sentence in paragraph two clearer."))
        forced = parse_revision_response("DECISION: APPLY_SMALL\nDOCUMENT:\nnew text", force_approval=True)
        self.assertEqual(forced["decision"], "PROPOSE_MAJOR")

    def test_assignment_requirements_extract_exact_paragraphs_and_format(self):
        requirements = parse_assignment_requirements("Write an exactly five-paragraph essay and include a title.")
        self.assertEqual(requirements["output_format"], "essay")
        self.assertEqual(requirements["exact_paragraph_count"], 5)
        self.assertTrue(requirements["title_requested"])

    def test_negated_outline_does_not_override_essay_format(self):
        requirements = parse_assignment_requirements(
            "Write exactly five paragraphs. Develop an essay, not an outline."
        )
        self.assertEqual(requirements["output_format"], "essay")
        self.assertEqual(requirements["exact_paragraph_count"], 5)

    def test_invalid_essay_map_is_not_passed_as_validated_context(self):
        draft = "Introduction.\n\nFirst body point.\n\nSecond body point.\n\nConclusion."
        with patch("brain.generate_chat", side_effect=["not valid json", draft]) as model:
            result = generate_assignment_response("Write an exactly four-paragraph essay about the design.",
                                                  "The supplied idea is design.", None)
        self.assertTrue(result["essay_plan_attempted"])
        self.assertFalse(result["essay_plan_included"])
        self.assertNotIn("VALIDATED ESSAY MAP", model.call_args_list[1].args[1])

    def test_explicit_supplied_points_create_a_deterministic_ordered_essay_map(self):
        assignment = (
            "Write exactly four paragraphs of an essay about the claim. Use only these points: "
            "evidence is missing; health claims require evidence; claims must be distinguished from evidence; "
            "conclusions should not exceed what sources support. Do not add facts."
        )
        draft = "Introduction.\n\nFirst point.\n\nSecond point.\n\nConclusion."
        with patch("brain.generate_chat", return_value=draft) as model:
            result = generate_assignment_response(assignment, "", None)
        self.assertTrue(result["essay_plan_included"])
        self.assertEqual(model.call_count, 1)
        request = model.call_args.args[1]
        self.assertIn('"map_source": "explicit supplied point list"', request)
        self.assertIn("health claims require evidence", request)
        self.assertIn("conclusions should not exceed what sources support", request)

    def test_evidence_integrity_prompt_marks_missing_evidence_without_invention(self):
        prompt = assignment_prompt("Write an essay using three research studies and statistics about this topic.", "", None)
        self.assertIn("Never invent research, publication names, statistics, quotations, citations, findings, or personal experiences", prompt)
        self.assertIn("[EVIDENCE NEEDED: ...]", prompt)

    def test_generation_repair_enforces_explicit_paragraph_count(self):
        two = "Paragraph one is developed.\n\nParagraph two is developed."
        five = "Paragraph one is developed.\n\nParagraph two is developed.\n\nParagraph three is developed.\n\nParagraph four is developed.\n\nParagraph five is developed."
        with patch("brain.generate_chat", side_effect=[two, five]) as model:
            generated = generate_assignment_response("Write exactly five paragraphs about the design.", "Balanced wings.", None)
        self.assertEqual(generated["actual_paragraph_count"], 5)
        self.assertTrue(generated["structure_repaired"])
        self.assertTrue(generated["structure_satisfied"])
        self.assertEqual(model.call_count, 2)
        self.assertIn("exactly 5 body paragraphs", model.call_args.args[1])

    def test_generation_repairs_short_paragraphs_using_sample_position_stats(self):
        opening = "The writer introduces the design and explains why the choice matters to the overall result."
        body = "The design choice affects the system because material decisions change its behavior. The explanation connects the cause to its consequence."
        closing = "This returns to the central point and explains its significance."
        profile = analyze_samples([("Sample Essay", f"{opening}\n\n{body}\n\n{closing}")])
        initial = "Short first.\n\nShort body.\n\nShort body.\n\nShort body.\n\nShort final."
        expanded = f"{opening}\n\n{body}\n\n{body}\n\n{body}\n\n{closing}"
        plan = json.dumps({"thesis": "The design choice affects system behavior.", "paragraphs": [
            {"role": "introduction"},
            {"role": "body", "point": "First design effect", "source_idea": "design"},
            {"role": "body", "point": "Second design effect", "source_idea": "design"},
            {"role": "body", "point": "Third design effect", "source_idea": "design"},
            {"role": "conclusion"},
        ]})
        with patch("brain.generate_chat", side_effect=[plan, initial, expanded]) as model:
            result = generate_assignment_response("Write an exactly five-paragraph essay explaining the design.",
                                                  "Use only the supplied design ideas.", profile)
        self.assertEqual(result["actual_paragraph_count"], 5)
        self.assertTrue(result["structure_satisfied"])
        self.assertTrue(result["style_length_repaired"])
        self.assertTrue(result["style_length_satisfied"])
        self.assertTrue(result["essay_plan_included"])
        self.assertEqual(model.call_count, 3)
        self.assertIn("VALIDATED ESSAY MAP", model.call_args_list[1].args[1])
        self.assertIn("VALIDATED ESSAY MAP", model.call_args_list[2].args[1])

    def test_generation_counts_body_paragraphs_without_counting_title(self):
        opening = "The writer introduces the design and explains why the choice matters to the overall result."
        body = "The design choice affects the system because material decisions change its behavior. The explanation connects the cause to its consequence."
        closing = "This returns to the central point and explains its significance."
        profile = analyze_samples([("Sample Essay", f"{opening}\n\n{body}\n\n{closing}")])
        title = "The Claim that aspartame Should be Avoided: A Lack of Evidence"
        initial = f"{title}\n\nShort opening.\n\nShort body.\n\nShort body.\n\nShort body.\n\nShort ending."
        expanded = f"{title}\n\n{opening}\n\n{body}\n\n{body}\n\n{body}\n\n{closing}"
        plan = json.dumps({"thesis": "The design choice affects system behavior.", "paragraphs": [
            {"role": "introduction"},
            {"role": "body", "point": "First design effect", "source_idea": "design"},
            {"role": "body", "point": "Second design effect", "source_idea": "design"},
            {"role": "body", "point": "Third design effect", "source_idea": "design"},
            {"role": "conclusion"},
        ]})
        with patch("brain.generate_chat", side_effect=[plan, initial, expanded]) as model:
            result = generate_assignment_response("Write an exactly five-paragraph essay explaining the design.",
                                                  "Use only the supplied design ideas.", profile)
        self.assertEqual(result["actual_paragraph_count"], 5)
        self.assertTrue(result["structure_satisfied"])
        self.assertTrue(result["style_length_repaired"])
        self.assertEqual(model.call_count, 3)
        self.assertIn("The Claim that aspartame Should be Avoided: A Lack of Evidence", result["document"])

    def test_generation_prompt_receives_selected_local_sample_paragraph(self):
        paragraph = ("The writer begins with a direct claim about the problem. The next sentence explains why the first detail matters, "
                     "then the paragraph connects that example to a broader consequence. This movement makes the reasoning visible without "
                     "turning the idea into a list of disconnected observations. A final sentence returns to the point and clarifies its significance.")
        sample_name = "SAMPLE 1 AP LANG ESSAY"
        profile = analyze_samples([(sample_name, paragraph)])
        archive = [{"name": sample_name, "text": paragraph, "analysis": profile["individual_profiles"][0]}]
        with patch("brain.generate_chat", return_value="First developed paragraph.\n\nSecond developed paragraph.") as model:
            generate_assignment_response("Write an AP Language essay in exactly two paragraphs.", "Use the example from the prompt.", profile, archive)
        system, sent_prompt = model.call_args.args[:2]
        self.assertIn("STYLE REFERENCE EXCERPTS", sent_prompt)
        self.assertIn("The writer begins with a direct claim about the problem.", sent_prompt)
        self.assertIn('"included_sample_count": 1', system)
        self.assertIn('"relevant_sample_count": 1', system)

    def test_assignment_messages_separate_style_from_user_assignment(self):
        profile = analyze_samples([("SAMPLE 1 AP LANG ESSAY", "The writer makes a claim. The example explains its effect.")])
        system, user = assignment_messages("Write exactly five paragraphs about an unfamiliar topic.", "Use these notes.", profile)
        self.assertIn("sentence_patterns", system)
        self.assertIn("paragraph_development_signals", system)
        self.assertIn("argument_and_evidence_signals", system)
        self.assertIn("ASSIGNMENT INSTRUCTIONS", user)
        self.assertIn("USER NOTES AND IDEAS", user)
        self.assertIn("exact_paragraph_count", user)
        self.assertIn("paragraph_style_profile", system)

    def test_essay_generation_prompt_receives_selected_sample_arc(self):
        sample = (
            "The topic begins with relevant context. The essay's main claim is that two causes explain the change.\n\n"
            "The first cause is a shift in policy. This paragraph explains why that point matters.\n\n"
            "A second cause is the change in public response. The example clarifies how it supports the claim.\n\n"
            "Together these causes explain the change. The conclusion connects them to the broader result."
        )
        name = "SAMPLE 1 AP LANG ESSAY"
        profile = analyze_samples([(name, sample)])
        archive = [{"name": name, "text": sample, "analysis": profile["individual_profiles"][0]}]
        system, user = assignment_messages("Write exactly four paragraphs as an essay about a new topic.",
                                           "Use only the supplied ideas.", profile, archive)
        self.assertIn("essay_organization_profile", system)
        self.assertIn("requested_paragraph_role_guidance", system)
        self.assertIn("OBSERVED ESSAY ARC (4 paragraphs)", user)
        self.assertIn("INTRODUCTION — final-sentence thesis candidate", user)
        self.assertIn("BODY TOPIC SENTENCES IN ORDER", user)
        self.assertIn("CONCLUSION — ending", user)
        self.assertIn("same order in the body", system)

    def test_generate_chat_sends_separate_roles_and_current_profile_content(self):
        class Response:
            def __enter__(self): return self
            def __exit__(self, *args): return False
            def read(self): return b'{"message":{"content":"ok"}}'

        with patch("brain.urllib.request.urlopen", return_value=Response()) as urlopen:
            self.assertEqual(generate_chat("STYLE DATA", "ASSIGNMENT DATA"), "ok")
        request = urlopen.call_args.args[0]
        payload = json.loads(request.data)
        self.assertEqual(request.full_url, "http://127.0.0.1:11434/api/chat")
        self.assertEqual(payload["messages"], [
            {"role": "system", "content": "STYLE DATA"},
            {"role": "user", "content": "ASSIGNMENT DATA"},
        ])
        self.assertEqual(payload["model"], "llama3.2:3b")

    def test_document_output_strips_process_notes_and_preface(self):
        raw = "Here is the draft you requested.\n\nThe actual document begins here.\n\nRevision Choices\nI made the style more analytical."
        self.assertEqual(clean_document_output(raw), "The actual document begins here.")

    def test_scoped_revision_preserves_other_paragraphs_exactly(self):
        original = "First paragraph stays.\n\nSecond paragraph has a point.\n\nThird paragraph stays."
        proposed = "First paragraph was changed.\n\nThe second paragraph now develops its reason and explains the evidence.\n\nThird paragraph was changed."
        result = preserve_scoped_paragraphs(original, proposed,
                                            "Rewrite the second paragraph only. Keep every other paragraph exactly unchanged.")
        self.assertEqual(result, "First paragraph stays.\n\nThe second paragraph now develops its reason and explains the evidence.\n\nThird paragraph stays.")
        self.assertIsNone(preserve_scoped_paragraphs(original, "Only one paragraph.", "Rewrite the second paragraph only."))

    def test_scoped_revision_sends_only_target_and_splices_exactly(self):
        original = "First paragraph stays.\n\nSecond paragraph has a point.\n\nThird paragraph stays."
        target = scoped_paragraph_target("Rewrite the second paragraph only. Preserve every other paragraph exactly.")
        self.assertEqual(target, 2)
        self.assertEqual(scoped_paragraph_target("Rewrite paragraph two only."), 2)
        system, user = scoped_revision_messages(original, target, "Assignment", "Notes",
                                                "Develop the explanation", None)
        self.assertIn("EXISTING PARAGRAPH 2:\nSecond paragraph has a point.", user)
        self.assertNotIn("First paragraph stays.", user)
        self.assertIn("MEASURED STYLE SIGNALS", system)
        self.assertNotIn("STYLE REFERENCE EXCERPTS", system)
        replacement = "The second paragraph develops the point because even wings reduce wobble. That steadier motion connects directly to the supplied idea of straighter flight."
        changed = splice_scoped_paragraph(original, replacement, target)
        self.assertEqual(changed, f"First paragraph stays.\n\n{replacement}\n\nThird paragraph stays.")
        model_returned_full_document = "Changed first.\n\nReplacement second.\n\nChanged third."
        recovered = splice_scoped_paragraph(original, model_returned_full_document, target)
        self.assertEqual(recovered, "First paragraph stays.\n\nReplacement second.\n\nThird paragraph stays.")
        self.assertIsNone(splice_scoped_paragraph(original, "One.\n\nTwo.", target))

    def test_workspace_persists_draft_messages_and_history(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "workspace.json"
            workspace = {"assignment": "Prompt", "notes": "Idea", "document": "Draft",
                         "messages": [{"role": "user", "content": "Revise."}],
                         "history": [{"document": "Older draft"}], "pending": None}
            save_workspace(workspace, path)
            loaded = load_workspace(path)
            self.assertEqual(loaded, workspace)

    def test_workspace_reset_clears_only_workspace_file_contents(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            workspace_path = root / "assignment_workspace.json"
            samples_path = root / "writing_samples.json"
            save_workspace({"assignment": "Prompt", "notes": "Idea", "document": "Draft",
                            "messages": [{"role": "user", "content": "Revise"}],
                            "history": [{"document": "Prior"}], "pending": {"document": "Proposal"}}, workspace_path)
            samples_path.write_text('[{"name":"kept","text":"Original sample"}]', encoding="utf-8")
            reset_workspace(workspace_path)
            self.assertEqual(load_workspace(workspace_path), {
                "assignment": "", "notes": "", "document": "", "messages": [], "history": [], "pending": None
            })
            self.assertEqual(json.loads(samples_path.read_text(encoding="utf-8"))[0]["text"], "Original sample")

    def test_newly_rebuilt_profile_is_included_in_assignment_prompt(self):
        library = [
            {"name": "First sample", "text": "This sentence explains the first idea.", "subject": "AP Language"},
            {"name": "New engineering sample", "text": "The design works because the wings are balanced. A short sentence follows.", "subject": "Aerospace / Engineering"},
        ]
        _, updated_profile = rebuild_library(library)
        prompt = assignment_prompt("Explain the design.", "Balanced wings", updated_profile)
        self.assertIn('"included_sample_count": 2', prompt)
        self.assertIn('"relevant_sample_count": 0', prompt)

    def test_generate_sends_the_constructed_prompt_unchanged_to_ollama(self):
        class Response:
            def __enter__(self): return self
            def __exit__(self, *args): return False
            def read(self): return b'{"response":"ok"}'

        profile = analyze_samples([("Sample 5", "The design works because the surface is smooth.", "Aerospace / Engineering")])
        prompt = assignment_prompt("Explain the engineering trade-off.", "", profile)
        with patch("brain.urllib.request.urlopen", return_value=Response()) as urlopen:
            self.assertEqual(generate(prompt), "ok")
        request = urlopen.call_args.args[0]
        payload = json.loads(request.data)
        self.assertEqual(payload["prompt"], prompt)
        self.assertIn("Sentence rhythm:", payload["prompt"])
        self.assertEqual(payload["model"], "llama3.2:3b")

    def test_generate_rejects_empty_ollama_response(self):
        class EmptyResponse:
            def __enter__(self): return self
            def __exit__(self, *args): return False
            def read(self): return b'{"response":"  "}'

        with patch("brain.urllib.request.urlopen", return_value=EmptyResponse()):
            with self.assertRaisesRegex(OllamaError, "empty response"):
                generate("test prompt")


if __name__ == "__main__":
    unittest.main()

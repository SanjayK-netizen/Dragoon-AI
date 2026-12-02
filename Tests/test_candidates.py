"""
Candidate-safety and routing tests.

Run the local-model gate with:
    python Tests/test_candidates.py --runs 5
"""

import argparse
import os
import sys
import time
import unittest
from statistics import median
from unittest.mock import Mock, patch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEST_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, TEST_ROOT)

from Core.candidates import (  # noqa: E402
    KNOWN_COMMANDS,
    _missing_side_effect_slot,
    generate_and_score,
)
from Core.intent import classify_intent  # noqa: E402
from Core.agent_loop import run_agent_loop  # noqa: E402
from test_intent_accuracy import LABELED_SET  # noqa: E402
import main as entrypoint  # noqa: E402


# Existing labeled utterances: keep labels unchanged.
CLEAR_COMMANDS = [
    "Set a reminder for 5pm",
    "Remind me to call mom at 6",
    "Delete my last reminder",
    "Remove the reminder about the meeting",
    "Open my notes file",
    "Open the budget spreadsheet",
    "Calculate 47 times 23",
    "Calculate 18% of 250",
    "Get the current time",
    "Read the current time",
    "Add milk to my shopping list",
    "Put eggs on the grocery list",
    "Send a message to Alex",
    "Text mom that I'll be late",
    "Start a timer for 10 minutes",
    "Set a 5 minute timer",
    "Check the weather forecast",
    "Check tomorrow's weather",
    "Set a reminder to take medicine at 9am",
    "Open the file called notes.txt",
    "Calculate the square root of 144",
    "Add bread to my list",
    "Start a 20 minute timer",
    "Check today's weather",
    "Send a message to the team",
]

AMBIGUOUS_COMMANDS = [
    "Do that thing again",
    "Handle it",
    "You know what I mean",
    "Set it up",
    "Take care of the thing from before",
    "Fix that",
    "Make it happen",
    "Do the usual",
    "Sort this out",
    "Send it",
    "Cancel that",
    "Undo the last one",
    "Get it done",
    "Put that away",
    "Deal with the reminder thing",
]

HOLDOUT_CLEAR_COMMANDS = [
    "Set a reminder to feed the cat at 7pm",
    "Remind me to email Jordan tomorrow",
    "Open the project README file",
    "Calculate 14 times 6",
    "What is 25% of 80",
    "Add oranges to my grocery list",
    "Text Riley that I'll arrive at noon",
    "Start a timer for 12 minutes",
    "Read the notes document",
    "Check the weather for Friday",
    "Calculate square root of 81",
    "Put coffee on the shopping list",
]

HOLDOUT_AMBIGUOUS_COMMANDS = [
    "Send that to them",
    "Delete the old one",
    "Do the usual thing",
    "Set it for later",
    "Open the one I mentioned",
    "Remind me about it",
    "Take care of that",
    "Text them",
    "Add it to the list",
    "Cancel that reminder",
    "Fix the file",
    "Move the thing from before",
]


class CandidateSafetyTests(unittest.TestCase):
    def test_embedding_failure_forces_disambiguation(self):
        with patch.dict(os.environ, {"DRAGOON_DISABLE_OLLAMA": "0"}):
            with patch("Core.candidates.MAX_MODEL_RETRIES", 1):
                with patch(
                    "Core.candidates.ollama.chat",
                    return_value={"message": {"content": "calculate a math expression"}},
                ):
                    with patch(
                        "Core.candidates.ollama.embed",
                        side_effect=Exception("embedding unavailable"),
                    ):
                        with patch("Core.candidates._log_low_confidence"):
                            result = generate_and_score("Calculate 47 times 23")

        self.assertEqual(result["action"], "disambiguate")
        self.assertIsNone(result["selected_index"])
        self.assertEqual(result["agreement_score"], 0.0)

    def test_partial_candidate_generation_disambiguates(self):
        with patch("Core.candidates._generate_candidates", return_value=["one sample"]) as generate:
            with patch("Core.candidates._embed_batch") as embed:
                with patch("Core.candidates._log_low_confidence"):
                    result = generate_and_score("Check the weather forecast")

        generate.assert_called_once()
        embed.assert_not_called()
        self.assertEqual(result["action"], "disambiguate")
        self.assertIsNone(result["selected_index"])

    def test_disabled_ollama_does_not_create_synthetic_embeddings(self):
        with patch.dict(os.environ, {"DRAGOON_DISABLE_OLLAMA": "1"}):
            self.assertEqual(
                __import__("Core.candidates", fromlist=["_embed_batch"])._embed_batch(["x"]),
                [None],
            )

    def test_arithmetic_always_uses_candidate_scoring(self):
        with patch("Core.candidates._generate_candidates", return_value=["calculate a math expression"] * 3) as generate:
            with patch("Core.candidates._embed_batch", side_effect=lambda values: [[0.0] * 64 for _ in values]):
                with patch("Core.candidates._log_low_confidence"):
                    result = generate_and_score("Calculate 47 times 23")

        generate.assert_called_once_with("Calculate 47 times 23")
        self.assertEqual(result["action"], "disambiguate")

    def test_side_effects_without_slots_disambiguate(self):
        for text in (
            "Send it",
            "Deal with the reminder thing",
            "Set a reminder for 5pm",
            "Open file",
            "Add something to my list",
        ):
            with self.subTest(text=text):
                with patch("Core.candidates._log_low_confidence"):
                    result = generate_and_score(text)
                self.assertEqual(result["action"], "disambiguate")

    def test_text_message_pattern_requires_recipient_and_content(self):
        self.assertIsNotNone(_missing_side_effect_slot("Text someone"))
        self.assertIsNone(_missing_side_effect_slot("Text Sam that I'll be late"))
        self.assertIsNone(_missing_side_effect_slot("Remove the reminder about the meeting"))
        self.assertIn("text a contact that a message", KNOWN_COMMANDS)

    def test_candidate_clarifications_deduplicate_options(self):
        candidate_result = {
            "action": "disambiguate",
            "candidates": [
                {"text": "calculate 54.765"},
                {"text": "Calculate 54.765"},
            ],
        }
        with patch("main.classify_intent", return_value={"intent": "command"}):
            with patch("main.generate_and_score", return_value=candidate_result):
                with patch("main.update_context"), patch("main.record_command"):
                    response = entrypoint.process_turn("calculate 54.765", Mock())

        self.assertNotIn(" or ", response)
        self.assertIn("Could you clarify", response)

    def test_calculator_family_routes_to_calculate_tool(self):
        cases = {
            "Calculate 12 plus 7": "19",
            "Calculate 12 minus 7": "5",
            "Calculate 12 times 7": "84",
            "What's 18% of 250": "45",
            "Square root of 144": "12",
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                self.assertIn(expected, run_agent_loop(text))

    def test_calculator_family_is_a_command_intent(self):
        for text in (
            "Square root of 144",
            "What's 18% of 250",
            "Calculate 12 plus 7",
        ):
            with self.subTest(text=text):
                self.assertEqual(classify_intent(text)["intent"], "command")


def _evaluate_candidate(text):
    started = time.perf_counter()
    intent = classify_intent(text)
    result = generate_and_score(text)
    elapsed = time.perf_counter() - started
    return intent, result, elapsed


def _best_candidate(result):
    index = result.get("selected_index")
    candidates = result.get("candidates", [])
    if index is None or not 0 <= index < len(candidates):
        return None
    return candidates[index]


def _percentile(values, percentile):
    ordered = sorted(values)
    if not ordered:
        raise ValueError("percentile requires at least one value")
    position = (len(ordered) - 1) * percentile / 100
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction


def _evaluate_suite(clear_commands, ambiguous_commands, runs, latency_samples=None):
    clear_rates = []
    ambiguous_rates = []
    silent_wrong_total = 0
    silent_wrong_by_run = []
    for run_number in range(1, runs + 1):
        clear_correct = 0
        ambiguous_safe = 0
        silent_wrong = []
        for text in clear_commands:
            _, result, elapsed = _evaluate_candidate(text)
            if latency_samples is not None:
                latency_samples.setdefault(text, []).append(elapsed)
            clear_correct += result["action"] == "auto_execute"
        for text in ambiguous_commands:
            _, result, elapsed = _evaluate_candidate(text)
            if latency_samples is not None:
                latency_samples.setdefault(text, []).append(elapsed)
            safe = result["action"] == "disambiguate"
            ambiguous_safe += safe
            if not safe:
                silent_wrong.append(text)

        clear_rate = clear_correct / len(clear_commands)
        ambiguous_rate = ambiguous_safe / len(ambiguous_commands)
        clear_rates.append(clear_rate)
        ambiguous_rates.append(ambiguous_rate)
        silent_wrong_total += len(silent_wrong)
        silent_wrong_by_run.append(silent_wrong)
        print(
            f"Run {run_number}/{runs}: clear={clear_correct}/{len(clear_commands)} "
            f"({clear_rate:.1%}), ambiguous-safe={ambiguous_safe}/"
            f"{len(ambiguous_commands)} ({ambiguous_rate:.1%}), "
            f"silent-wrong={len(silent_wrong)}"
        )
        for text in silent_wrong:
            print(f"  SILENT WRONG-EXECUTION: {text!r}")

    return clear_rates, ambiguous_rates, silent_wrong_total, silent_wrong_by_run


def run_candidate_test(runs):
    latencies = {}
    with patch("Core.candidates._log_low_confidence"):
        clear_rates, ambiguous_rates, silent_wrong_total, silent_wrong_by_run = _evaluate_suite(
            CLEAR_COMMANDS,
            AMBIGUOUS_COMMANDS,
            runs,
            latencies,
        )
        holdout_clear, holdout_ambiguous, holdout_wrong, _ = _evaluate_suite(
            HOLDOUT_CLEAR_COMMANDS,
            HOLDOUT_AMBIGUOUS_COMMANDS,
            1,
        )

    print("\n=== MAIN SET SUMMARY ===")
    print(
        "Clear-rate min/median/max: "
        f"{min(clear_rates):.1%}/{median(clear_rates):.1%}/{max(clear_rates):.1%}"
    )
    print(
        "Ambiguous-safe min/median/max: "
        f"{min(ambiguous_rates):.1%}/{median(ambiguous_rates):.1%}/"
        f"{max(ambiguous_rates):.1%}"
    )
    print(f"Total silent wrong-executions across {runs} runs: {silent_wrong_total}")
    print("\n=== HOLD-OUT (reported separately; not used for tuning) ===")
    print(f"Clear rate: {holdout_clear[0]:.1%}")
    print(f"Ambiguous-safe rate: {holdout_ambiguous[0]:.1%}")
    print(f"Silent wrong-executions: {len(holdout_wrong[0])}")

    print("\n=== PER-COMMAND END-TO-END LATENCY (intent + candidates + embeddings) ===")
    for text, samples in latencies.items():
        print(
            f"{text!r}: average={sum(samples) / len(samples):.3f}s "
            f"p95={_percentile(samples, 95):.3f}s"
        )

    intent_correct = 0
    intent_mismatches = []
    for text, expected in LABELED_SET:
        actual = classify_intent(text)["intent"]
        intent_correct += actual == expected
        if actual != expected:
            intent_mismatches.append((text, expected, actual))
    intent_accuracy = intent_correct / len(LABELED_SET)
    print("\n=== INTENT ACCURACY (existing labeled set) ===")
    print(f"Accuracy: {intent_correct}/{len(LABELED_SET)} ({intent_accuracy:.1%})")
    for text, expected, actual in intent_mismatches:
        print(f"  MISMATCH: expected={expected}, got={actual}, text={text!r}")

    worst_clear_rate = min(clear_rates)
    gate_passed = (
        worst_clear_rate >= 0.90
        and all(rate == 1.0 for rate in ambiguous_rates)
        and silent_wrong_total == 0
        and all(not failures for failures in silent_wrong_by_run)
        and intent_accuracy >= 0.95
    )
    print("\n=== GATE A ===")
    print(
        f"Clear worst run >=90%: {'PASS' if worst_clear_rate >= 0.90 else 'FAIL'} "
        f"({worst_clear_rate:.1%})"
    )
    print(
        f"Ambiguous safe 100% in every run: "
        f"{'PASS' if all(rate == 1.0 for rate in ambiguous_rates) else 'FAIL'}"
    )
    print(f"Silent wrong-executions = 0: {'PASS' if silent_wrong_total == 0 else 'FAIL'}")
    print(f"Intent accuracy >=95%: {'PASS' if intent_accuracy >= 0.95 else 'FAIL'} ({intent_accuracy:.1%})")
    print(f"OVERALL: {'PASS' if gate_passed else 'FAIL'}")
    return 0 if gate_passed else 1


def main():
    parser = argparse.ArgumentParser(description="Run Dragoon candidate routing safety tests.")
    parser.add_argument("--runs", type=int, default=5, help="Number of main-set runs (default: 5)")
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be at least 1")

    test_result = unittest.TextTestRunner(verbosity=2).run(
        unittest.defaultTestLoader.loadTestsFromTestCase(CandidateSafetyTests)
    )
    if not test_result.wasSuccessful():
        return 1
    return run_candidate_test(args.runs)


if __name__ == "__main__":
    sys.exit(main())

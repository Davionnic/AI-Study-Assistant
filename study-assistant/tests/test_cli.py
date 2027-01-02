"""Offline tests for the command-line tools ask.py and quiz_cli.py.

The CLIs are run with a small driver that swaps in fake retriever and chat
model objects, so no Groq key, network, or embedding download is needed.
"""

import json
import os
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent

# Runs a CLI module after replacing the RAG pieces it uses with fakes.
# FAKE_MODE picks the behaviour: "notes", "empty" (nothing indexed), or a Groq failure.
DRIVER = textwrap.dedent(
    """
    import os, runpy, sys
    import httpx, groq
    import rag

    mode = os.environ.get("FAKE_MODE", "notes")

    def response(code):
        return httpx.Response(code, request=httpx.Request("POST", "https://api.groq.com"))

    def fail_if_needed():
        if mode == "missing_key":
            raise groq.GroqError("The api_key client option must be set")
        if mode == "rate_limit":
            raise groq.RateLimitError("rate limited", response=response(429), body=None)

    def fake_ask(question):
        fail_if_needed()
        if mode == "empty":
            return {"answer": rag.NO_NOTES_MESSAGE, "sources": []}
        return {
            "answer": "Processes are scheduled by the OS.",
            "sources": [{"source": "data/notes.pdf", "page": 1}],
        }

    def fake_make_quiz(topic, n=3):
        fail_if_needed()
        if mode == "no_generation":
            raise AssertionError("Offline replay attempted a model call")
        if mode == "invalid_quiz":
            raise rag.InvalidQuizError("The model did not return a valid quiz.")
        if mode == "empty":
            return {"questions": []}
        return {"questions": [
            {"question": f"Question {i}?", "choices": ["w", "x", "y", "z"],
             "answer_index": 1, "explanation": "Because x."}
            for i in range(1, n + 1)
        ]}

    rag.ask = fake_ask
    rag.make_quiz = fake_make_quiz
    module = sys.argv.pop(1)
    runpy.run_module(module, run_name="__main__")
    """
)


def run_cli(module, stdin, mode="notes", drop_key=False, args=()):
    env = dict(os.environ, FAKE_MODE=mode, HF_HUB_OFFLINE="1", GROQ_API_KEY="test-key")
    if drop_key:
        env.pop("GROQ_API_KEY", None)
    return subprocess.run(
        [sys.executable, "-c", DRIVER, module, *map(str, args)],
        cwd=HERE, env=env, input=stdin, capture_output=True, text=True, timeout=120,
    )


class AskCliTests(unittest.TestCase):
    def test_answer_lists_each_source_page_once(self):
        r = run_cli("ask", "What schedules processes?\nexit\n")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("Answer: Processes are scheduled by the OS.", r.stdout)
        self.assertEqual(r.stdout.count("- data/notes.pdf (page 1)"), 1)

    def test_blank_question_is_skipped(self):
        r = run_cli("ask", "   \nexit\n")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertNotIn("Answer:", r.stdout)

    def test_quit_word_and_end_of_input_exit_cleanly(self):
        self.assertEqual(run_cli("ask", "QUIT\n").returncode, 0)
        r = run_cli("ask", "")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertNotIn("Traceback", r.stderr)

    def test_empty_index_shows_no_notes_message(self):
        r = run_cli("ask", "anything?\nexit\n", mode="empty")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("No notes have been indexed yet", r.stdout)

    def test_groq_failure_prints_message_and_keeps_running(self):
        r = run_cli("ask", "q1\nq2\nexit\n", mode="rate_limit")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertNotIn("Traceback", r.stderr)
        self.assertEqual(r.stdout.count("Groq rate limit reached"), 2)

    def test_missing_key_does_not_crash_at_startup(self):
        # The old ask.py built the Groq client at import and crashed before the first prompt.
        env = {k: v for k, v in os.environ.items() if k != "GROQ_API_KEY"}
        r = subprocess.run(
            [sys.executable, "ask.py"], cwd=HERE, env=env, input="exit\n",
            capture_output=True, text=True, timeout=120,
        )
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertNotIn("Traceback", r.stderr)


class QuizCliTests(unittest.TestCase):
    def test_scores_answers_and_shows_percentage(self):
        # Default 3 questions, correct answer is B. Answers: b (lower case), A, B.
        r = run_cli("quiz_cli", "processes\n\nb\nA\nB\n", mode="quiz")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("Q3.", r.stdout)
        self.assertIn("Score: 2/3 (67%)", r.stdout)

    def test_invalid_answer_is_asked_again_not_marked_wrong(self):
        r = run_cli("quiz_cli", "processes\n1\nE\n\nB\n", mode="quiz")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(r.stdout.count("Please type A, B, C or D."), 2)
        self.assertNotIn("Wrong", r.stdout)
        self.assertIn("Score: 1/1 (100%)", r.stdout)

    def test_question_count_out_of_range_is_rejected(self):
        for bad in ("0", "11", "abc"):
            with self.subTest(bad=bad):
                r = run_cli("quiz_cli", f"processes\n{bad}\n", mode="quiz")
                self.assertEqual(r.returncode, 1)
                self.assertIn("Please enter a number from 1 to 10.", r.stdout)

    def test_save_missing_parent_dir_fails_before_generation(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "missing_dir" / "quiz.json"
            r = run_cli("quiz_cli", "", "--save", str(target), mode="no_generation")
            self.assertEqual(r.returncode, 1, r.stderr)
            self.assertIn("does not exist", r.stdout)

    def test_load_quiz_accepts_utf8_bom(self):
        import json

        payload = {
            "questions": [
                {
                    "question": "Q?",
                    "choices": ["A", "B", "C", "D"],
                    "answer_index": 1,
                    "explanation": "E",
                }
            ]
        }
        with tempfile.TemporaryDirectory() as tmp:
            deck = Path(tmp) / "bom.json"
            deck.write_bytes(b"\xef\xbb\xbf" + json.dumps(payload).encode("utf-8"))
            r = run_cli("quiz_cli", "B\n", "--load", str(deck), mode="no_generation")
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn("Score: 1/1 (100%)", r.stdout)

    def test_blank_topic_is_rejected(self):
        r = run_cli("quiz_cli", "   \n", mode="quiz")
        self.assertEqual(r.returncode, 1)
        self.assertIn("Please enter a topic.", r.stdout)

    def test_no_questions_does_not_print_zero_over_zero(self):
        r = run_cli("quiz_cli", "processes\n\n", mode="empty")
        self.assertEqual(r.returncode, 1)
        self.assertIn("No notes have been indexed yet", r.stdout)
        self.assertNotIn("Score: 0/0", r.stdout)

    def test_groq_failure_prints_message_without_traceback(self):
        r = run_cli("quiz_cli", "processes\n\n", mode="missing_key", drop_key=True)
        self.assertEqual(r.returncode, 1)
        self.assertIn("GROQ_API_KEY is not set", r.stdout)
        self.assertNotIn("Traceback", r.stderr)

    def test_end_of_input_mid_quiz_stops_cleanly(self):
        r = run_cli("quiz_cli", "processes\n\nB\n", mode="quiz")
        self.assertEqual(r.returncode, 1)
        self.assertIn("Quiz stopped.", r.stdout)
        self.assertNotIn("Traceback", r.stderr)

    def test_saves_generated_quiz_then_replays_it_without_model_calls(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "practice.json"
            saved = run_cli("quiz_cli", "processes\n2\nB\nA\n", mode="quiz",
                            args=("--save", path))
            self.assertEqual(saved.returncode, 0, saved.stderr)
            self.assertIn("Score: 1/2 (50%)", saved.stdout)
            payload = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(len(payload["questions"]), 2)
            self.assertEqual(payload["questions"][1]["answer_index"], 1)

            replayed = run_cli("quiz_cli", "B\nB\n", mode="no_generation", drop_key=True,
                               args=("--load", path))
            self.assertEqual(replayed.returncode, 0, replayed.stderr)
            self.assertIn("Question 2?", replayed.stdout)
            self.assertIn("Why: Because x.", replayed.stdout)
            self.assertIn("Score: 2/2 (100%)", replayed.stdout)
            self.assertNotIn("Quiz topic:", replayed.stdout)

    def test_rejects_existing_export_before_generation_and_keeps_its_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "existing.json"
            path.write_text("keep this", encoding="utf-8")
            r = run_cli("quiz_cli", "", mode="no_generation", args=("--save", path))
            self.assertEqual(r.returncode, 1, r.stderr)
            self.assertIn("already exists", r.stdout)
            self.assertEqual(path.read_text(encoding="utf-8"), "keep this")

    def test_rejects_invalid_imports_without_prompting_or_model_calls(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "invalid.json"
            for payload in (
                "not json",
                '{"questions":[]}',
                '{"questions":[{"question":"q","choices":["a","b"],"answer_index":0,"explanation":"e"}]}',
                '{"questions":[{"question":"q","choices":["a","b","c","d"],"answer_index":4,"explanation":"e"}]}',
            ):
                with self.subTest(payload=payload):
                    path.write_text(payload, encoding="utf-8")
                    r = run_cli("quiz_cli", "", mode="no_generation", args=("--load", path))
                    self.assertEqual(r.returncode, 1, r.stderr)
                    self.assertIn("Could not load quiz", r.stdout)
                    self.assertNotIn("Your answer", r.stdout)
                    self.assertNotIn("Traceback", r.stderr)

    def test_invalid_quiz_error_prints_message_without_traceback(self):
        r = run_cli("quiz_cli", "processes\n\n", mode="invalid_quiz")
        self.assertEqual(r.returncode, 1)
        self.assertIn("valid quiz", r.stdout)
        self.assertNotIn("Traceback", r.stderr)


if __name__ == "__main__":
    unittest.main()

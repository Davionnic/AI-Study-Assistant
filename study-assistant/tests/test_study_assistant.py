"""Tests for the study assistant that need no Groq API key, network, or embedding download.

The retriever and the chat model are replaced with small fakes, so these tests
exercise the real prompt wiring, source formatting, quiz schema, API validation,
eval refusal check, and ingest rebuild logic.

Run from study-assistant/:  python -m unittest discover -s tests -v
"""

import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))

import groq  # noqa: E402
import httpx  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from langchain_core.language_models.fake_chat_models import FakeListChatModel  # noqa: E402
from langchain_core.runnables import RunnableLambda  # noqa: E402
from pydantic import ValidationError  # noqa: E402

import api  # noqa: E402
import eval as eval_script  # noqa: E402
import ingest  # noqa: E402
import rag  # noqa: E402


def doc(text, source="data/notes.pdf", page=0):
    return SimpleNamespace(page_content=text, metadata={"source": source, "page": page})


class FakeRetriever:
    def __init__(self, docs):
        self.docs = docs
        self.queries = []

    def invoke(self, query):
        self.queries.append(query)
        return self.docs


class ImportTests(unittest.TestCase):
    def test_modules_import_without_groq_key(self):
        env = {k: v for k, v in os.environ.items() if k != "GROQ_API_KEY"}
        code = "import rag, api, eval, ingest; print('ok')"
        result = subprocess.run(
            [sys.executable, "-c", code], cwd=HERE, env=env, capture_output=True, text=True, timeout=120
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("ok", result.stdout)

    def test_nothing_loaded_at_import(self):
        self.assertIsNone(rag._retriever)
        self.assertIsNone(rag._llm)


class AskTests(unittest.TestCase):
    def test_ask_returns_answer_and_one_based_pages(self):
        retriever = FakeRetriever([doc("A process is a program in execution.", page=0),
                                   doc("A thread shares memory.", source="data/threads.pdf", page=4)])
        llm = FakeListChatModel(responses=["A process is a program in execution."])
        with mock.patch.object(rag, "get_retriever", return_value=retriever), \
             mock.patch.object(rag, "get_llm", return_value=llm):
            result = rag.ask("What is a process?")

        self.assertEqual(retriever.queries, ["What is a process?"])
        self.assertEqual(result["answer"], "A process is a program in execution.")
        self.assertEqual(
            result["sources"],
            [{"source": "data/notes.pdf", "page": 1}, {"source": "data/threads.pdf", "page": 5}],
        )

    def test_ask_handles_missing_metadata(self):
        retriever = FakeRetriever([SimpleNamespace(page_content="text", metadata={})])
        llm = FakeListChatModel(responses=["answer"])
        with mock.patch.object(rag, "get_retriever", return_value=retriever), \
             mock.patch.object(rag, "get_llm", return_value=llm):
            result = rag.ask("q")
        self.assertEqual(result["sources"], [{"source": "Unknown source", "page": 1}])

    def test_ask_and_make_quiz_skip_blank_chunks_and_normalize_list_content(self):
        blank_retriever = FakeRetriever([
            SimpleNamespace(page_content=None, metadata={}),
            SimpleNamespace(page_content="   ", metadata={}),
        ])
        llm = mock.Mock()
        with mock.patch.object(rag, "get_retriever", return_value=blank_retriever), \
             mock.patch.object(rag, "get_llm", return_value=llm):
            self.assertEqual(rag.ask("q"), {"answer": rag.NO_NOTES_MESSAGE, "sources": []})
            self.assertEqual(rag.make_quiz("topic", 1), {"questions": []})
        llm.assert_not_called()

        retriever = FakeRetriever([doc("A process is a program in execution.")])
        list_llm = RunnableLambda(
            lambda _: SimpleNamespace(content=[{"type": "text", "text": "A process."}])
        )
        with mock.patch.object(rag, "get_retriever", return_value=retriever), \
             mock.patch.object(rag, "get_llm", return_value=list_llm):
            res = rag.ask("What is a process?")
        self.assertEqual(res["answer"], "A process.")

    def test_collect_sources_handles_none_page(self):
        chunks = [SimpleNamespace(page_content="text", metadata={"source": "a.pdf", "page": None})]
        self.assertEqual(rag.collect_sources(chunks), [{"source": "a.pdf", "page": 1}])

    def test_ask_and_collect_sources_exclude_blank_chunks_and_none(self):
        self.assertEqual(rag.collect_sources(None), [])
        retriever = FakeRetriever([
            doc("   ", source="data/blank.pdf", page=0),
            doc("A process is a program in execution.", source="data/notes.pdf", page=0),
        ])
        llm = FakeListChatModel(responses=["A process."])
        with mock.patch.object(rag, "get_retriever", return_value=retriever), \
             mock.patch.object(rag, "get_llm", return_value=llm):
            result = rag.ask("What is a process?")
        self.assertEqual(result["sources"], [{"source": "data/notes.pdf", "page": 1}])

    def test_collect_sources_clamps_negative_page_and_blank_source(self):
        chunks = [
            SimpleNamespace(page_content="t1", metadata={"source": None, "page": -2}),
            SimpleNamespace(page_content="t2", metadata={"source": "   ", "page": 1}),
            SimpleNamespace(page_content="t3", metadata={"source": "  b.pdf  ", "page": 0}),
        ]
        self.assertEqual(
            rag.collect_sources(chunks),
            [
                {"source": "Unknown source", "page": 1},
                {"source": "Unknown source", "page": 2},
                {"source": "b.pdf", "page": 1},
            ],
        )


    def test_collect_sources_handles_none_or_non_dict_metadata(self):
        chunks = [
            SimpleNamespace(page_content="a", metadata=None),
            SimpleNamespace(page_content="b", metadata=["not", "a", "dict"]),
            SimpleNamespace(page_content="c"),  # no metadata attribute at all
            SimpleNamespace(page_content="d", metadata={"source": "ok.pdf", "page": 2}),
        ]
        self.assertEqual(
            rag.collect_sources(chunks),
            [{"source": "Unknown source", "page": 1}, {"source": "ok.pdf", "page": 3}],
        )


GOOD_QUIZ = {
    "questions": [
        {
            "question": "What is a process?",
            "choices": ["A program in execution", "A file", "A disk", "A cable"],
            "answer_index": 0,
            "explanation": "The notes define a process as a program in execution.",
        }
    ]
}


class QuizSchemaTests(unittest.TestCase):
    def _question(self, **overrides):
        q = dict(GOOD_QUIZ["questions"][0])
        q.update(overrides)
        return {"questions": [q]}

    def test_valid_quiz_accepted(self):
        quiz = rag.Quiz.model_validate(GOOD_QUIZ)
        self.assertEqual(quiz.questions[0].answer_index, 0)

    def test_rejects_wrong_number_of_choices(self):
        with self.assertRaises(ValidationError):
            rag.Quiz.model_validate(self._question(choices=["A", "B", "C"]))
        with self.assertRaises(ValidationError):
            rag.Quiz.model_validate(self._question(choices=["A", "B", "C", "D", "E"]))

    def test_rejects_answer_index_out_of_range(self):
        for bad in (-1, 4, True, False):
            with self.subTest(answer_index=bad), self.assertRaises(ValidationError):
                rag.Quiz.model_validate(self._question(answer_index=bad))

    def test_rejects_blank_question_explanation_or_choices(self):
        for overrides in (
            {"question": "   "},
            {"explanation": ""},
            {"choices": ["A", "   ", "C", "D"]},
        ):
            with self.subTest(overrides=overrides), self.assertRaises(ValidationError):
                rag.Quiz.model_validate(self._question(**overrides))
        padded = rag.Quiz.model_validate(
            self._question(question="  Q?  ", choices=[" A ", " B ", " C ", " D "], explanation="  E  ")
        )
        self.assertEqual(padded.questions[0].question, "Q?")
        self.assertEqual(padded.questions[0].choices, ["A", "B", "C", "D"])
        self.assertEqual(padded.questions[0].explanation, "E")


class MakeQuizTests(unittest.TestCase):
    def test_make_quiz_returns_plain_dict(self):
        retriever = FakeRetriever([doc("A process is a program in execution.")])
        structured = RunnableLambda(lambda prompt_value: rag.Quiz.model_validate(GOOD_QUIZ))
        llm = mock.Mock()
        llm.with_structured_output.return_value = structured
        with mock.patch.object(rag, "get_retriever", return_value=retriever), \
             mock.patch.object(rag, "get_llm", return_value=llm):
            result = rag.make_quiz("processes", 1)

        llm.with_structured_output.assert_called_once_with(rag.Quiz)
        self.assertEqual(result, GOOD_QUIZ)
        self.assertEqual(retriever.queries, ["processes"])

    def test_make_quiz_validates_count_and_none_response(self):
        for bad in (0, 11, True, "3"):
            with self.subTest(n=bad), self.assertRaises(ValueError):
                rag.make_quiz("processes", bad)

        retriever = FakeRetriever([doc("A process is a program in execution.")])
        llm = mock.Mock()
        llm.with_structured_output.return_value = RunnableLambda(lambda _: None)
        with mock.patch.object(rag, "get_retriever", return_value=retriever), \
             mock.patch.object(rag, "get_llm", return_value=llm):
            with self.assertRaisesRegex(ValueError, "valid quiz"):
                rag.make_quiz("processes", 1)

        llm.with_structured_output.return_value = RunnableLambda(lambda _: rag.Quiz(questions=[]))
        with mock.patch.object(rag, "get_retriever", return_value=retriever), \
             mock.patch.object(rag, "get_llm", return_value=llm):
            with self.assertRaises(rag.InvalidQuizError):
                rag.make_quiz("processes", 1)

        llm.with_structured_output.return_value = RunnableLambda(
            lambda _: rag.Quiz.model_validate({"questions": [{"question": "q", "choices": ["only1"], "answer_index": 0, "explanation": "e"}]})
        )
        with mock.patch.object(rag, "get_retriever", return_value=retriever), \
             mock.patch.object(rag, "get_llm", return_value=llm):
            with self.assertRaises(rag.InvalidQuizError):
                rag.make_quiz("processes", 1)

        llm.with_structured_output.return_value = RunnableLambda(lambda _: {"questions": []})
        with mock.patch.object(rag, "get_retriever", return_value=retriever), \
             mock.patch.object(rag, "get_llm", return_value=llm):
            with self.assertRaises(rag.InvalidQuizError):
                rag.make_quiz("processes", 1)

        from langchain_core.exceptions import OutputParserException

        def raise_parse_error(_):
            raise OutputParserException("malformed json")

        llm.with_structured_output.return_value = RunnableLambda(raise_parse_error)
        with (
            mock.patch.object(rag, "get_retriever", return_value=retriever),
            mock.patch.object(rag, "get_llm", return_value=llm),
            self.assertRaises(rag.InvalidQuizError),
        ):
            rag.make_quiz("processes", 1)

        twelve = rag.Quiz.model_validate(
            {"questions": [GOOD_QUIZ["questions"][0] for _ in range(12)]}
        )
        llm.with_structured_output.return_value = RunnableLambda(lambda _: twelve)
        with (
            mock.patch.object(rag, "get_retriever", return_value=retriever),
            mock.patch.object(rag, "get_llm", return_value=llm),
        ):
            capped = rag.make_quiz("processes", 3)
        self.assertEqual(len(capped["questions"]), 3)


class ApiTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(api.app)

    def test_health(self):
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"status": "ok"})

    def test_ask_strips_whitespace_and_returns_result(self):
        fake = mock.Mock(return_value={"answer": "42", "sources": []})
        with mock.patch.object(api, "ask", fake):
            response = self.client.post("/ask", json={"question": "  meaning?  "})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"answer": "42", "sources": []})
        fake.assert_called_once_with("meaning?")

    def test_ask_rejects_blank_question(self):
        fake = mock.Mock()
        with mock.patch.object(api, "ask", fake):
            for blank in ("", "   ", "\n\t"):
                with self.subTest(question=blank):
                    response = self.client.post("/ask", json={"question": blank})
                    self.assertEqual(response.status_code, 422)
        fake.assert_not_called()

    def test_quiz_defaults_to_three_questions(self):
        fake = mock.Mock(return_value=GOOD_QUIZ)
        with mock.patch.object(api, "make_quiz", fake):
            response = self.client.post("/quiz", json={"topic": "processes"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), GOOD_QUIZ)
        fake.assert_called_once_with("processes", 3)

    def test_quiz_rejects_bad_n_and_blank_topic(self):
        fake = mock.Mock()
        bad_bodies = [
            {"topic": "os", "n": 0},
            {"topic": "os", "n": -1},
            {"topic": "os", "n": 11},
            {"topic": "os", "n": 1000},
            {"topic": "os", "n": True},
            {"topic": "   ", "n": 3},
        ]
        with mock.patch.object(api, "make_quiz", fake):
            for body in bad_bodies:
                with self.subTest(body=body):
                    response = self.client.post("/quiz", json=body)
                    self.assertEqual(response.status_code, 422)
        fake.assert_not_called()

    def test_quiz_accepts_bounds(self):
        fake = mock.Mock(return_value=GOOD_QUIZ)
        with mock.patch.object(api, "make_quiz", fake):
            for n in (1, 10):
                response = self.client.post("/quiz", json={"topic": "os", "n": n})
                self.assertEqual(response.status_code, 200)

    def test_max_length_applied_after_stripping_whitespace(self):
        fake_ask = mock.Mock(return_value={"answer": "ok", "sources": []})
        fake_quiz = mock.Mock(return_value=GOOD_QUIZ)
        with mock.patch.object(api, "ask", fake_ask), mock.patch.object(api, "make_quiz", fake_quiz):
            padded_q = "  " + ("x" * api.MAX_QUESTION_LENGTH) + "  "
            self.assertEqual(self.client.post("/ask", json={"question": padded_q}).status_code, 200)
            fake_ask.assert_called_once_with("x" * api.MAX_QUESTION_LENGTH)
            self.assertEqual(
                self.client.post("/ask", json={"question": "x" * (api.MAX_QUESTION_LENGTH + 1)}).status_code,
                422,
            )

            padded_t = "  " + ("y" * api.MAX_TOPIC_LENGTH) + "  "
            self.assertEqual(self.client.post("/quiz", json={"topic": padded_t}).status_code, 200)
            fake_quiz.assert_called_once_with("y" * api.MAX_TOPIC_LENGTH, 3)
            self.assertEqual(
                self.client.post("/quiz", json={"topic": "y" * (api.MAX_TOPIC_LENGTH + 1)}).status_code,
                422,
            )


class EvalTests(unittest.TestCase):
    def test_refusal_detection(self):
        self.assertTrue(eval_script.is_refusal("I don't know."))
        self.assertTrue(eval_script.is_refusal("I don\u2019t know based on the notes."))
        self.assertTrue(eval_script.is_refusal("I do not know the answer."))
        self.assertFalse(eval_script.is_refusal("Argentina won the 2022 FIFA World Cup."))

    def test_main_handles_groq_error(self):
        err = groq.RateLimitError("rate limited", response=groq_response(429), body=None)
        with mock.patch.object(eval_script, "ask", side_effect=err), \
             mock.patch("builtins.print"):
            self.assertEqual(eval_script.main(), 1)

    def test_main_short_circuits_on_no_notes_without_calling_judge(self):
        with mock.patch.object(
            eval_script, "ask", return_value={"answer": rag.NO_NOTES_MESSAGE, "sources": []}
        ), mock.patch.object(eval_script, "get_llm") as llm_mock, mock.patch("builtins.print"):
            self.assertEqual(eval_script.main(), 1)
        llm_mock.assert_not_called()

    def test_main_returns_nonzero_when_any_case_fails_and_zero_when_all_pass(self):
        sample_tests = [{"question": "Who won?", "refuse": True}]
        with mock.patch.object(eval_script, "tests", sample_tests), \
             mock.patch.object(eval_script, "ask", return_value={"answer": "I guess Bob.", "sources": []}), \
             mock.patch("builtins.print"):
            self.assertEqual(eval_script.main(), 1)

        with mock.patch.object(eval_script, "tests", sample_tests), \
             mock.patch.object(eval_script, "ask", return_value={"answer": "I don't know.", "sources": []}), \
             mock.patch("builtins.print"):
            self.assertEqual(eval_script.main(), 0)

    def test_main_fails_on_empty_suite_and_missing_keywords(self):
        with mock.patch.object(eval_script, "tests", []), \
             mock.patch.object(eval_script, "ask") as ask_mock, \
             mock.patch("builtins.print"):
            self.assertEqual(eval_script.main(), 1)
        ask_mock.assert_not_called()

        bad_case = [{"question": "Missing keywords?"}]
        with mock.patch.object(eval_script, "tests", bad_case), \
             mock.patch.object(eval_script, "ask") as ask_mock, \
             mock.patch("builtins.print"):
            self.assertEqual(eval_script.main(), 1)
        ask_mock.assert_not_called()


class FakeEmbeddings:
    """Deterministic tiny embeddings so the ingest test needs no model download."""

    def embed_documents(self, texts):
        return [[float(len(t)), 1.0, 0.5] for t in texts]

    def embed_query(self, text):
        return [float(len(text)), 1.0, 0.5]


def write_pdf(path: Path, text: str) -> None:
    content = f"BT /F1 18 Tf 72 720 Td ({text}) Tj ET".encode()
    objs = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R "
        b"/Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length %d >>\nstream\n" % len(content) + content + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out = b"%PDF-1.4\n"
    offsets = []
    for i, obj in enumerate(objs, 1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % i + obj + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objs) + 1)
    out += b"".join(b"%010d 00000 n \n" % o for o in offsets)
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objs) + 1, xref)
    path.write_bytes(out)


class IngestTests(unittest.TestCase):
    @contextmanager
    def chroma_workspace(self):
        """Release every real persistent client before deleting the test directory."""
        from langchain_chroma import Chroma

        stores = []

        def open_chroma(*args, **kwargs):
            store = Chroma(*args, **kwargs)
            stores.append(store)
            return store

        with tempfile.TemporaryDirectory() as tmp:
            try:
                with mock.patch.object(ingest, "Chroma", side_effect=open_chroma):
                    yield tmp, open_chroma
            finally:
                for store in reversed(stores):
                    store._client.close()

    def test_rerunning_ingest_does_not_duplicate_chunks(self):
        with self.chroma_workspace() as (tmp, open_chroma):
            tmp = Path(tmp)
            data = tmp / "data"
            data.mkdir()
            write_pdf(data / "notes.pdf", "A process is a program in execution.")
            db_dir = str(tmp / "chroma_db")

            with mock.patch.object(ingest, "DATA_DIR", data), \
                 mock.patch.object(ingest, "DB_DIR", db_dir), \
                 mock.patch.object(ingest, "HuggingFaceEmbeddings", return_value=FakeEmbeddings()), \
                 mock.patch("builtins.print"):
                ingest.main()
                ingest.main()

            db = open_chroma(persist_directory=db_dir, embedding_function=FakeEmbeddings())
            self.assertEqual(db._collection.count(), 1)

    def test_reingest_reuses_embedding_model_and_keeps_index_on_write_failure(self):
        from langchain_chroma import Chroma

        self.assertIs(ingest.EMBEDDING_MODEL, rag.EMBEDDING_MODEL)
        with self.chroma_workspace() as (tmp, open_chroma):
            tmp = Path(tmp)
            data = tmp / "data"
            data.mkdir()
            write_pdf(data / "notes.pdf", "Original process notes.")
            db_dir = str(tmp / "chroma_db")

            with mock.patch.object(ingest, "DATA_DIR", data), \
                 mock.patch.object(ingest, "DB_DIR", db_dir), \
                 mock.patch.object(ingest, "HuggingFaceEmbeddings", return_value=FakeEmbeddings()), \
                 mock.patch("builtins.print"):
                ingest.main()

                write_pdf(data / "notes.pdf", "Updated notes that fail mid-write.")
                with mock.patch.object(Chroma, "add_documents", side_effect=RuntimeError("disk full")):
                    with self.assertRaisesRegex(RuntimeError, "disk full"):
                        ingest.main()

            db = open_chroma(persist_directory=db_dir, embedding_function=FakeEmbeddings())
            self.assertEqual(db._collection.count(), 1)

    def test_ingest_with_no_pdfs_keeps_existing_index(self):
        with self.chroma_workspace() as (tmp, open_chroma):
            tmp = Path(tmp)
            data = tmp / "data"
            data.mkdir()
            write_pdf(data / "notes.pdf", "A process is a program in execution.")
            db_dir = str(tmp / "chroma_db")
            empty = tmp / "empty"
            empty.mkdir()

            patches = [
                mock.patch.object(ingest, "DB_DIR", db_dir),
                mock.patch.object(ingest, "HuggingFaceEmbeddings", return_value=FakeEmbeddings()),
                mock.patch("builtins.print"),
            ]
            for p in patches:
                p.start()
            try:
                with mock.patch.object(ingest, "DATA_DIR", data):
                    ingest.main()
                with mock.patch.object(ingest, "DATA_DIR", empty):
                    ingest.main()
            finally:
                for p in patches:
                    p.stop()

            db = open_chroma(persist_directory=db_dir, embedding_function=FakeEmbeddings())
            self.assertEqual(db._collection.count(), 1)


class SourceAndEmptyIndexTests(unittest.TestCase):
    def test_sources_list_each_page_once(self):
        retriever = FakeRetriever([
            doc("chunk one", page=2),
            doc("chunk two from the same page", page=2),
            doc("chunk three", page=3),
            doc("other file", source="data/threads.pdf", page=2),
        ])
        llm = FakeListChatModel(responses=["answer"])
        with mock.patch.object(rag, "get_retriever", return_value=retriever), \
             mock.patch.object(rag, "get_llm", return_value=llm):
            result = rag.ask("q")
        self.assertEqual(
            result["sources"],
            [
                {"source": "data/notes.pdf", "page": 3},
                {"source": "data/notes.pdf", "page": 4},
                {"source": "data/threads.pdf", "page": 3},
            ],
        )

    def test_ask_without_indexed_notes_skips_model(self):
        llm = mock.Mock()
        with mock.patch.object(rag, "get_retriever", return_value=FakeRetriever([])), \
             mock.patch.object(rag, "get_llm", llm):
            result = rag.ask("What is a process?")
        self.assertEqual(result, {"answer": rag.NO_NOTES_MESSAGE, "sources": []})
        llm.assert_not_called()

    def test_quiz_without_indexed_notes_skips_model(self):
        llm = mock.Mock()
        with mock.patch.object(rag, "get_retriever", return_value=FakeRetriever([])), \
             mock.patch.object(rag, "get_llm", llm):
            result = rag.make_quiz("processes")
        self.assertEqual(result, {"questions": []})
        llm.assert_not_called()


def groq_response(status_code):
    return httpx.Response(status_code, request=httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions"))


class ApiErrorHandlingTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(api.app, raise_server_exceptions=False)

    def _post_with_failure(self, path, body, error):
        with mock.patch.object(api, "ask", side_effect=error), \
             mock.patch.object(api, "make_quiz", side_effect=error):
            return self.client.post(path, json=body)

    def test_missing_api_key_returns_503_with_hint(self):
        error = groq.GroqError("The api_key client option must be set ...")
        for env_val in (None, "   "):
            with mock.patch.dict(os.environ, {}, clear=False):
                if env_val is None:
                    os.environ.pop("GROQ_API_KEY", None)
                else:
                    os.environ["GROQ_API_KEY"] = env_val
                for path, body in (("/ask", {"question": "q"}), ("/quiz", {"topic": "os"})):
                    with self.subTest(env_val=env_val, path=path):
                        response = self._post_with_failure(path, body, error)
                        self.assertEqual(response.status_code, 503)
                        self.assertIn("GROQ_API_KEY is not set", response.json()["detail"])

    def test_invalid_api_key_returns_503(self):
        error = groq.AuthenticationError("Invalid API Key", response=groq_response(401), body=None)
        response = self._post_with_failure("/ask", {"question": "q"}, error)
        self.assertEqual(response.status_code, 503)
        self.assertIn("rejected the API key", response.json()["detail"])

    def test_rate_limit_returns_503(self):
        error = groq.RateLimitError("rate limited", response=groq_response(429), body=None)
        response = self._post_with_failure("/quiz", {"topic": "os"}, error)
        self.assertEqual(response.status_code, 503)
        self.assertIn("rate limit", response.json()["detail"])

    def test_connection_error_returns_503(self):
        request = httpx.Request("POST", "https://api.groq.com")
        for error in (groq.APIConnectionError(request=request), groq.APITimeoutError(request=request)):
            with self.subTest(error=type(error).__name__):
                response = self._post_with_failure("/ask", {"question": "q"}, error)
                self.assertEqual(response.status_code, 503)
                self.assertIn("Could not reach", response.json()["detail"])

    def test_other_groq_error_returns_502(self):
        with mock.patch.dict(os.environ, {"GROQ_API_KEY": "set-for-test"}):
            error = groq.InternalServerError("upstream", response=groq_response(500), body=None)
            response = self._post_with_failure("/ask", {"question": "q"}, error)
        self.assertEqual(response.status_code, 502)

    def test_invalid_quiz_error_returns_502(self):
        with mock.patch.object(api, "make_quiz", side_effect=rag.InvalidQuizError("The model did not return a valid quiz.")):
            response = self.client.post("/quiz", json={"topic": "os", "n": 2})
        self.assertEqual(response.status_code, 502)
        self.assertIn("valid quiz", response.json()["detail"])

    def test_unexpected_errors_are_not_hidden(self):
        with mock.patch.object(api, "ask", side_effect=RuntimeError("bug")):
            response = self.client.post("/ask", json={"question": "q"})
        self.assertEqual(response.status_code, 500)

    def test_too_long_question_and_topic_rejected(self):
        ask_fake, quiz_fake = mock.Mock(), mock.Mock()
        with mock.patch.object(api, "ask", ask_fake), mock.patch.object(api, "make_quiz", quiz_fake):
            response = self.client.post("/ask", json={"question": "x" * (api.MAX_QUESTION_LENGTH + 1)})
            self.assertEqual(response.status_code, 422)
            response = self.client.post("/quiz", json={"topic": "x" * (api.MAX_TOPIC_LENGTH + 1)})
            self.assertEqual(response.status_code, 422)
            # At the limit is fine.
            ask_fake.return_value = {"answer": "a", "sources": []}
            quiz_fake.return_value = GOOD_QUIZ
            self.assertEqual(
                self.client.post("/ask", json={"question": "x" * api.MAX_QUESTION_LENGTH}).status_code, 200
            )
            self.assertEqual(
                self.client.post("/quiz", json={"topic": "x" * api.MAX_TOPIC_LENGTH}).status_code, 200
            )


class InputGuardTests(unittest.TestCase):
    def test_ask_rejects_blank_none_and_non_string_questions(self):
        for bad in ("", "   ", "\n\t", None, 5, b"question", ["question"]):
            with (
                self.subTest(question=bad),
                mock.patch.object(rag, "get_retriever") as retriever,
                mock.patch.object(rag, "get_llm") as llm,
                self.assertRaisesRegex(ValueError, "question must not be blank"),
            ):
                rag.ask(bad)
            retriever.assert_not_called()
            llm.assert_not_called()

    def test_ask_strips_question_before_retrieval(self):
        retriever = FakeRetriever([])
        with mock.patch.object(rag, "get_retriever", return_value=retriever):
            rag.ask("  What is a process?  ")
        self.assertEqual(retriever.queries, ["What is a process?"])

    def test_make_quiz_rejects_blank_none_and_non_string_topics(self):
        for bad in ("", "   ", "\n\t", None, 5, b"topic", ["topic"]):
            with (
                self.subTest(topic=bad),
                mock.patch.object(rag, "get_retriever") as retriever,
                mock.patch.object(rag, "get_llm") as llm,
                self.assertRaisesRegex(ValueError, "topic must not be blank"),
            ):
                rag.make_quiz(bad)
            retriever.assert_not_called()
            llm.assert_not_called()

    def test_make_quiz_strips_topic_before_retrieval(self):
        retriever = FakeRetriever([])
        with mock.patch.object(rag, "get_retriever", return_value=retriever):
            self.assertEqual(rag.make_quiz("  processes  ", 1), {"questions": []})
        self.assertEqual(retriever.queries, ["processes"])


class EvalValidationTests(unittest.TestCase):
    def run_main(self, cases):
        with (
            mock.patch.object(eval_script, "tests", cases),
            mock.patch.object(eval_script, "ask") as ask_mock,
            mock.patch.object(eval_script, "get_llm") as llm_mock,
            mock.patch("builtins.print") as print_mock,
        ):
            code = eval_script.main()
        printed = " ".join(str(c.args[0]) for c in print_mock.call_args_list if c.args)
        return code, ask_mock, llm_mock, printed

    def test_invalid_cases_fail_before_any_model_call(self):
        good = {"question": "What is Pabili Po?", "keywords": ["game"]}
        bad_cases = [
            ("not a dict", "eval test case must be a dict"),
            ({"keywords": ["game"]}, "missing a valid question"),
            ({"question": "   ", "keywords": ["game"]}, "missing a valid question"),
            ({"question": None, "keywords": ["game"]}, "missing a valid question"),
            ({"question": 7, "keywords": ["game"]}, "missing a valid question"),
            ({"question": "No keywords?"}, "missing valid keywords"),
            ({"question": "Empty keywords?", "keywords": []}, "missing valid keywords"),
            ({"question": "Keywords not a list?", "keywords": "game"}, "missing valid keywords"),
            ({"question": "Blank keyword?", "keywords": ["game", "  "]}, "missing valid keywords"),
            ({"question": "Non-string keyword?", "keywords": ["game", 3]}, "missing valid keywords"),
        ]
        for bad, message in bad_cases:
            # The bad case comes last, so a valid first case must still not reach the model.
            with self.subTest(case=bad):
                code, ask_mock, llm_mock, printed = self.run_main([good, bad])
                self.assertEqual(code, 1)
                self.assertIn(message, printed)
                ask_mock.assert_not_called()
                llm_mock.assert_not_called()

    def test_refusal_case_does_not_need_keywords(self):
        cases = [{"question": "Who won?", "refuse": True}]
        refusal = {"answer": "I don't know.", "sources": []}
        with (
            mock.patch.object(eval_script, "tests", cases),
            mock.patch.object(eval_script, "ask", return_value=refusal) as ask_mock,
            mock.patch("builtins.print"),
        ):
            self.assertEqual(eval_script.main(), 0)
        ask_mock.assert_called_once_with("Who won?")

    def test_non_boolean_refuse_fails_before_any_model_call(self):
        good = {"question": "What is Pabili Po?", "keywords": ["game"]}
        for bad_refuse in ("yes", "true", 1, 0, None, [True]):
            with self.subTest(refuse=bad_refuse):
                bad = {"question": "Who won?", "refuse": bad_refuse}
                code, ask_mock, llm_mock, printed = self.run_main([good, bad])
                self.assertEqual(code, 1)
                self.assertIn("'refuse' must be a boolean", printed)
                ask_mock.assert_not_called()
                llm_mock.assert_not_called()

    def test_boolean_refuse_false_still_requires_keywords(self):
        code, ask_mock, _, printed = self.run_main([{"question": "Who won?", "refuse": False}])
        self.assertEqual(code, 1)
        self.assertIn("missing valid keywords", printed)
        ask_mock.assert_not_called()

    def test_non_string_model_answer_fails_cleanly(self):
        cases = [{"question": "Who won?", "refuse": True}]
        for bad_answer in (None, 42, ["I don't know."], {"text": "I don't know."}):
            with self.subTest(answer=bad_answer):
                with (
                    mock.patch.object(eval_script, "tests", cases),
                    mock.patch.object(eval_script, "ask", return_value={"answer": bad_answer, "sources": []}),
                    mock.patch.object(eval_script, "get_llm") as llm_mock,
                    mock.patch("builtins.print") as print_mock,
                ):
                    code = eval_script.main()
                printed = " ".join(str(c.args[0]) for c in print_mock.call_args_list if c.args)
                self.assertEqual(code, 1)
                self.assertIn("non-string answer", printed)
                llm_mock.assert_not_called()

        with (
            mock.patch.object(eval_script, "tests", cases),
            mock.patch.object(eval_script, "ask", return_value={"sources": []}),
            mock.patch("builtins.print") as print_mock,
        ):
            self.assertEqual(eval_script.main(), 1)
        printed = " ".join(str(c.args[0]) for c in print_mock.call_args_list if c.args)
        self.assertIn("non-string answer", printed)

    def test_keywords_are_stripped_before_matching(self):
        class JudgeLLM:
            def with_structured_output(self, schema):
                return RunnableLambda(lambda _: eval_script.Verdict(correct=True, reason="ok"))

        def run(keywords, answer):
            with (
                mock.patch.object(eval_script, "tests", [{"question": "What is Pabili Po?", "keywords": keywords}]),
                mock.patch.object(
                    eval_script, "ask", return_value={"answer": answer, "sources": [{"source": "a.pdf"}]}
                ),
                mock.patch.object(eval_script, "get_llm", return_value=JudgeLLM()),
                mock.patch("builtins.print") as print_mock,
            ):
                code = eval_script.main()
            printed = " ".join(str(c.args[0]) for c in print_mock.call_args_list if c.args)
            return code, printed

        code, printed = run(["  Game\t", " android "], "It is an Android game.")
        self.assertEqual(code, 0, printed)
        self.assertIn("keywords=True", printed)

        code, printed = run(["  Game  "], "It is a puzzle.")
        self.assertEqual(code, 1, printed)
        self.assertIn("keywords=False", printed)

    def test_malformed_judge_verdict_fails_cleanly(self):
        from langchain_core.exceptions import OutputParserException

        def _run_with_judge(fn):
            class BadJudgeLLM:
                def with_structured_output(self, schema):
                    return RunnableLambda(fn)

            with (
                mock.patch.object(eval_script, "tests", [{"question": "Q?", "keywords": ["ok"]}]),
                mock.patch.object(
                    eval_script, "ask", return_value={"answer": "ok", "sources": [{"source": "a.pdf"}]}
                ),
                mock.patch.object(eval_script, "get_llm", return_value=BadJudgeLLM()),
                mock.patch("builtins.print") as print_mock,
            ):
                code = eval_script.main()
            return code, " ".join(str(c.args[0]) for c in print_mock.call_args_list if c.args)

        def _raise_parser(_):
            raise OutputParserException("bad verdict json")

        for fn in (_raise_parser, lambda _: {"correct": True, "reason": "dict"}):
            code, printed = _run_with_judge(fn)
            self.assertEqual(code, 1, printed)
            self.assertIn("invalid verdict", printed)

    def test_validates_source_expected_facts_generators_and_non_dict_result(self):
        good = {"question": "Q?", "keywords": ["ok"]}
        for bad in (
            {"question": "Q?", "keywords": ["ok"], "source": "   "},
            {"question": "Q?", "keywords": ["ok"], "expected_facts": "   "},
        ):
            code, ask_mock, llm_mock, _ = self.run_main([good, bad])
            self.assertEqual(code, 1)
            ask_mock.assert_not_called()
            llm_mock.assert_not_called()

        with mock.patch("builtins.print"):
            self.assertEqual(
                eval_script.main(
                    cases=(c for c in [{"question": "Who?", "refuse": True}]),
                    answer_fn=lambda _q: None,
                ),
                1,
            )


if __name__ == "__main__":
    unittest.main()

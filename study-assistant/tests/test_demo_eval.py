"""Offline smoke tests for the isolated evaluation workflow."""

import unittest
from types import SimpleNamespace
from unittest import mock

from langchain_core.embeddings import Embeddings
from langchain_core.runnables import RunnableLambda

import eval as eval_script
import rag


class FakeEmbeddings(Embeddings):
    def embed_documents(self, texts):
        return [[1.0, float(len(text) % 7), 0.5] for text in texts]

    def embed_query(self, text):
        return [1.0, float(len(text) % 7), 0.5]


class DemoEvalTests(unittest.TestCase):
    def test_demo_executes_retrieval_and_grading_without_opening_personal_index(self):
        prompts = []
        responses = {
            "How long is the Ardent library's standard loan period?": (
                "fourteen days", "standard loan period is fourteen days"
            ),
            "On what day is the Fern laboratory temperature log reviewed?": (
                "Monday", "temperature log every Monday"
            ),
            "Where does the Orion seminar take place?": (
                "Room 204", "takes place in Room 204"
            ),
            "What is the Ardent library's annual membership fee?": (
                "I don't know.", "fictional Ardent library"
            ),
        }

        def respond(prompt):
            message = prompt.to_string()
            prompts.append(message)
            question = message.rsplit("Question: ", 1)[1]
            answer, expected_context = responses[question]
            self.assertIn(expected_context, message)
            self.assertNotIn("private user notes", message)
            return SimpleNamespace(content=answer)

        judge_model = mock.Mock()
        judge_model.with_structured_output.return_value = RunnableLambda(
            lambda _: eval_script.Verdict(correct=True, reason="expected")
        )
        with (
            mock.patch.object(rag, "has_groq_key", return_value=True),
            mock.patch.object(rag, "get_retriever", side_effect=AssertionError("personal index opened")),
            mock.patch("langchain_huggingface.HuggingFaceEmbeddings", return_value=FakeEmbeddings()),
            mock.patch.object(rag, "get_llm", return_value=RunnableLambda(respond)),
            mock.patch.object(eval_script, "get_llm", return_value=judge_model),
            mock.patch("builtins.print") as print_mock,
        ):
            self.assertEqual(eval_script.cli(["--demo"]), 0)
            self.assertEqual(eval_script.cli(["--demo"]), 0)
        self.assertEqual(len(prompts), 8)
        printed = " ".join(str(c.args[0]) for c in print_mock.call_args_list if c.args)
        self.assertIn("Score: 4/4", printed)
        self.assertIn("source=True", printed)

    def test_wrong_source_fails_even_when_model_and_keyword_pass(self):
        case = {"question": "Where?", "keywords": ["204"], "source": "demo-seminar-notes"}
        judge_model = mock.Mock()
        judge_model.with_structured_output.return_value = RunnableLambda(
            lambda _: eval_script.Verdict(correct=True, reason="expected")
        )
        with (
            mock.patch.object(eval_script, "get_llm", return_value=judge_model),
            mock.patch("builtins.print"),
        ):
            code = eval_script.main(
                [case], lambda _: {"answer": "204", "sources": [{"source": "wrong"}]}
            )
        self.assertEqual(code, 1)

    def test_demo_without_key_fails_before_loading_embeddings(self):
        with (
            mock.patch.object(rag, "has_groq_key", return_value=False),
            mock.patch("langchain_huggingface.HuggingFaceEmbeddings") as embeddings,
            mock.patch("builtins.print"),
        ):
            self.assertEqual(eval_script.cli(["--demo"]), 1)
        embeddings.assert_not_called()


if __name__ == "__main__":
    unittest.main()

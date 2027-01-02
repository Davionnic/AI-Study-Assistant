import argparse
import sys

import groq
from pydantic import BaseModel
from langchain_core.prompts import ChatPromptTemplate
from rag import NO_NOTES_MESSAGE, ask, get_llm, groq_error_message

# Example test cases: replace the questions and keywords with real facts from your PDFs
tests = [
    {"question": "What is Pabili Po?", "keywords": ["game"]},
    {"question": "What platform is Pabili Po made for?", "keywords": ["android"]},
    {"question": "Who won the 2022 FIFA World Cup?", "refuse": True},
]

class Verdict(BaseModel):
    correct: bool
    reason: str

judge_prompt = ChatPromptTemplate.from_template(
    "You are grading a study assistant.\n"
    "Question: {question}\nAnswer: {answer}\nExpected facts: {keywords}\n"
    "Is the answer correct and consistent with the expected facts?"
)

def is_refusal(answer: str) -> bool:
    lower = answer.lower().replace("\u2019", "'")
    return "don't know" in lower or "do not know" in lower

def main(cases=None, answer_fn=None) -> int:
    raw_cases = tests if cases is None else cases
    cases = list(raw_cases) if raw_cases is not None else []
    answer_fn = ask if answer_fn is None else answer_fn
    if not cases:
        print("No eval test cases configured.")
        return 1
    for t in cases:
        if not isinstance(t, dict):
            print(f"Error: eval test case must be a dict, got {type(t).__name__}")
            return 1
        question = t.get("question")
        if not isinstance(question, str) or not question.strip():
            print(f"Error: eval test case is missing a valid question: {t!r}")
            return 1
        if "refuse" in t and not isinstance(t["refuse"], bool):
            print(f"Error: eval test case 'refuse' must be a boolean: {question!r}")
            return 1
        if "source" in t and t["source"] is not None:
            if not isinstance(t["source"], str) or not t["source"].strip():
                print(f"Error: eval test case 'source' must be a non-blank string: {question!r}")
                return 1
        if "expected_facts" in t and t["expected_facts"] is not None:
            ef = t["expected_facts"]
            valid_ef = (isinstance(ef, str) and bool(ef.strip())) or (
                isinstance(ef, list)
                and bool(ef)
                and all(isinstance(x, str) and bool(x.strip()) for x in ef)
            )
            if not valid_ef:
                print(f"Error: eval test case 'expected_facts' is invalid: {question!r}")
                return 1
        if not t.get("refuse"):
            keywords = t.get("keywords")
            if (
                not isinstance(keywords, list)
                or not keywords
                or not all(isinstance(k, str) and k.strip() for k in keywords)
            ):
                print(f"Error: eval test case is missing valid keywords: {question!r}")
                return 1
    judge = None
    passed = 0
    for t in cases:
        try:
            result = answer_fn(t["question"])
        except groq.GroqError as exc:
            print(f"Error: {groq_error_message(exc)}")
            return 1
        if not isinstance(result, dict):
            print(f"Error: model returned a non-dict response for {t['question']!r}")
            return 1
        answer = result.get("answer")
        if not isinstance(answer, str):
            print(f"Error: model returned a non-string answer for {t['question']!r}")
            return 1
        lower = answer.lower()

        if answer == NO_NOTES_MESSAGE and not result.get("sources"):
            print(NO_NOTES_MESSAGE)
            return 1

        if t.get("refuse"):
            ok = is_refusal(answer)
            reason = "refused" if ok else "answered something it shouldn't"
        else:
            from langchain_core.exceptions import OutputParserException
            from pydantic import ValidationError

            if judge is None:
                try:
                    judge = judge_prompt | get_llm().with_structured_output(Verdict)
                except groq.GroqError as exc:
                    print(f"Error: {groq_error_message(exc)}")
                    return 1
            keyword_ok = all(k.strip().lower() in lower for k in t["keywords"])
            try:
                verdict = judge.invoke({"question": t["question"], "answer": answer, "keywords": t.get("expected_facts", t["keywords"])})
            except groq.GroqError as exc:
                print(f"Error: {groq_error_message(exc)}")
                return 1
            except (ValidationError, OutputParserException):
                verdict = None
            valid_verdict = isinstance(verdict, Verdict)
            expected_source = t.get("source")
            source_ok = expected_source is None or any(
                isinstance(source, dict) and source.get("source") == expected_source
                for source in (result.get("sources") or [])
            )
            ok = keyword_ok and source_ok and valid_verdict and verdict.correct
            judge_reason = verdict.reason if valid_verdict else "invalid verdict returned"
            reason = f"keywords={keyword_ok}, source={source_ok}, judge={bool(valid_verdict and verdict.correct)} ({judge_reason})"

        passed += ok
        print(f"{'PASS' if ok else 'FAIL'} | {t['question']}\n   {reason}\n")

    print(f"Score: {passed}/{len(cases)}")
    return 0 if passed == len(cases) else 1


def run_demo() -> int:
    """Grade public sample notes with an isolated in-memory Chroma collection."""
    from uuid import uuid4

    from langchain_chroma import Chroma
    from langchain_core.documents import Document
    from langchain_huggingface import HuggingFaceEmbeddings

    from rag import EMBEDDING_MODEL, has_groq_key

    if not has_groq_key():
        print("GROQ_API_KEY is not set. Copy .env.example to .env and add your Groq API key.")
        return 1

    # Synthetic course notes, deliberately independent of the user's PDFs.
    notes = [
        Document(page_content="In the fictional Ardent library, the borrowing limit is seven books. "
                 "The standard loan period is fourteen days.",
                 metadata={"source": "demo-library-notes", "page": 0}),
        Document(page_content="The fictional Fern laboratory stores samples at four degrees Celsius. "
                 "A curator reviews the temperature log every Monday.",
                 metadata={"source": "demo-lab-notes", "page": 0}),
        Document(page_content="The fictional Orion seminar takes place in Room 204. "
                 "Participants submit a one-page reflection by Friday.",
                 metadata={"source": "demo-seminar-notes", "page": 0}),
    ]
    demo_cases = [
        {"question": "How long is the Ardent library's standard loan period?",
         "keywords": ["days"], "source": "demo-library-notes"},
        {"question": "On what day is the Fern laboratory temperature log reviewed?",
         "keywords": ["monday"], "source": "demo-lab-notes"},
        {"question": "Where does the Orion seminar take place?",
         "keywords": ["204"], "source": "demo-seminar-notes"},
        {"question": "What is the Ardent library's annual membership fee?", "refuse": True},
    ]
    # Accept both spelled-out and numeric answers in the loan-period check
    # through the judge's semantic expected fact. The explicit keyword is
    # retained as an additional format-independent check.
    demo_cases[0]["expected_facts"] = "fourteen (14) days"
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    store = Chroma(collection_name=f"study_eval_{uuid4().hex}", embedding_function=embeddings)
    try:
        store.add_documents(notes)
        retriever = store.as_retriever(search_kwargs={"k": 4})
        print("Running demo eval on bundled synthetic notes (not your indexed PDFs).")
        return main(demo_cases, lambda question: ask(question, retriever=retriever))
    finally:
        store.delete_collection()


def cli(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Grade a study assistant's answers.")
    parser.add_argument("--demo", action="store_true",
                        help="Use bundled synthetic notes in a separate in-memory index.")
    args = parser.parse_args(argv)
    return run_demo() if args.demo else main()


if __name__ == "__main__":
    sys.exit(cli())

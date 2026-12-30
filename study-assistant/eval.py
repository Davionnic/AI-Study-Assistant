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

def main() -> int:
    if not tests:
        print("No eval test cases configured.")
        return 1
    for t in tests:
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
    for t in tests:
        try:
            result = ask(t["question"])
        except groq.GroqError as exc:
            print(f"Error: {groq_error_message(exc)}")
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
                verdict = judge.invoke({"question": t["question"], "answer": answer, "keywords": t["keywords"]})
            except groq.GroqError as exc:
                print(f"Error: {groq_error_message(exc)}")
                return 1
            except (ValidationError, OutputParserException):
                verdict = None
            valid_verdict = isinstance(verdict, Verdict)
            ok = keyword_ok and valid_verdict and verdict.correct
            judge_reason = verdict.reason if valid_verdict else "invalid verdict returned"
            reason = f"keywords={keyword_ok}, judge={bool(valid_verdict and verdict.correct)} ({judge_reason})"

        passed += ok
        print(f"{'PASS' if ok else 'FAIL'} | {t['question']}\n   {reason}\n")

    print(f"Score: {passed}/{len(tests)}")
    return 0 if passed == len(tests) else 1


if __name__ == "__main__":
    sys.exit(main())

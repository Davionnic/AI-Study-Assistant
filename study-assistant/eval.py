from pydantic import BaseModel
from langchain_core.prompts import ChatPromptTemplate
from rag import ask, llm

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
judge = judge_prompt | llm.with_structured_output(Verdict)

passed = 0
for t in tests:
    result = ask(t["question"])
    answer = result["answer"]
    lower = answer.lower()

    if t.get("refuse"):
        ok = "don't know" in lower or "do not know" in lower
        reason = "refused" if ok else "answered something it shouldn't"
    else:
        keyword_ok = all(k.lower() in lower for k in t["keywords"])
        verdict = judge.invoke({"question": t["question"], "answer": answer, "keywords": t["keywords"]})
        ok = keyword_ok and verdict.correct
        reason = f"keywords={keyword_ok}, judge={verdict.correct} ({verdict.reason})"

    passed += ok
    print(f"{'PASS' if ok else 'FAIL'} | {t['question']}\n   {reason}\n")

print(f"Score: {passed}/{len(tests)}")
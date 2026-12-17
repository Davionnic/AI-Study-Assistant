"""Interactive question-and-answer over your notes (command line).

Uses the same rag.ask() as the API, so the CLI gets the same behaviour:
the empty-index message, sources listed once per page, and a plain-language
message instead of a traceback when Groq fails.
"""
import sys

import groq

from rag import ask, groq_error_message

PROMPT = "Enter your question (or 'exit' to quit): "
QUIT_WORDS = {"exit", "quit"}


def print_result(result: dict) -> None:
    print(f"Answer: {result['answer']}")
    if result["sources"]:
        print("\nSources:")
        for s in result["sources"]:
            print(f"- {s['source']} (page {s['page']})")


def main() -> int:
    while True:
        try:
            question = input(PROMPT).strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0

        if question.lower() in QUIT_WORDS:
            return 0
        if not question:
            # Don't spend a retrieval or model call on an empty question.
            continue

        try:
            result = ask(question)
        except groq.GroqError as exc:
            print(f"Error: {groq_error_message(exc)}")
            continue
        except KeyboardInterrupt:
            print()
            return 0

        print_result(result)
        print()


if __name__ == "__main__":
    sys.exit(main())

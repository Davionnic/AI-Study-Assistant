"""Multiple-choice quiz over your notes (command line).

Asks for a topic, shows each question with choices A-D, and reports the score.
Invalid answers are asked again instead of being counted as wrong, and Groq
failures or missing notes are reported with a clear message.
"""
import sys

import groq

from rag import InvalidQuizError, NO_NOTES_MESSAGE, groq_error_message, make_quiz

LETTERS = "ABCD"
DEFAULT_QUESTIONS = 3
MIN_QUESTIONS = 1
MAX_QUESTIONS = 10  # same limits as the API's n


def read_question_count(text: str) -> int | None:
    """Parse the requested number of questions; None if it is not 1-10."""
    text = text.strip()
    if not text:
        return DEFAULT_QUESTIONS
    if not (text.isascii() and text.isdigit()):  # "²".isdigit() is True but int("²") fails
        return None
    n = int(text)
    return n if MIN_QUESTIONS <= n <= MAX_QUESTIONS else None


def read_answer() -> str:
    """Ask until the user types A, B, C or D (any case)."""
    while True:
        guess = input("Your answer (A-D): ").strip().upper()
        # len check: an empty string is "in" LETTERS, so a blank line must not pass.
        if len(guess) == 1 and guess in LETTERS:
            return guess
        print("Please type A, B, C or D.")


def run_quiz(quiz: dict) -> None:
    questions = quiz["questions"]
    if not questions:
        print(NO_NOTES_MESSAGE)
        return
    score = 0
    for i, q in enumerate(questions, start=1):
        print(f"\nQ{i}. {q['question']}")
        for letter, choice in zip(LETTERS, q["choices"]):
            print(f"  {letter}. {choice}")
        guess = read_answer()
        correct = LETTERS[q["answer_index"]]
        if guess == correct:
            score += 1
            print("Correct!")
        else:
            print(f"Wrong, it's {correct}.")
        print("Why:", q["explanation"])

    percent = round(100 * score / len(questions))
    print(f"\nScore: {score}/{len(questions)} ({percent}%)")


def main() -> int:
    try:
        topic = input("Quiz topic: ").strip()
        if not topic:
            print("Please enter a topic.")
            return 1
        n = read_question_count(
            input(f"How many questions ({MIN_QUESTIONS}-{MAX_QUESTIONS}, Enter for {DEFAULT_QUESTIONS})? ")
        )
        if n is None:
            print(f"Please enter a number from {MIN_QUESTIONS} to {MAX_QUESTIONS}.")
            return 1

        try:
            quiz = make_quiz(topic, n)
        except groq.GroqError as exc:
            print(f"Error: {groq_error_message(exc)}")
            return 1
        except InvalidQuizError as exc:
            print(f"Error: {exc}")
            return 1

        if not quiz["questions"]:
            # Nothing indexed (or the model returned no questions): don't print "Score: 0/0".
            print(NO_NOTES_MESSAGE)
            return 1

        run_quiz(quiz)
        return 0
    except (EOFError, KeyboardInterrupt):
        print("\nQuiz stopped.")
        return 1


if __name__ == "__main__":
    sys.exit(main())

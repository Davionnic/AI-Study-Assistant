"""Multiple-choice quiz over your notes (command line).

Asks for a topic, shows each question with choices A-D, and reports the score.
Invalid answers are asked again instead of being counted as wrong, and Groq
failures or missing notes are reported with a clear message.
"""
import argparse
import sys
from pathlib import Path

import groq

from pydantic import ValidationError
from rag import InvalidQuizError, NO_NOTES_MESSAGE, Quiz, groq_error_message, make_quiz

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


def validate_saved_quiz(quiz: Quiz) -> Quiz:
    if not MIN_QUESTIONS <= len(quiz.questions) <= MAX_QUESTIONS:
        raise InvalidQuizError(f"Saved quizzes must contain {MIN_QUESTIONS}-{MAX_QUESTIONS} questions.")
    return quiz


def load_quiz(path: Path) -> dict:
    """Read the same question schema returned by the quiz API, without model calls."""
    try:
        quiz = Quiz.model_validate_json(path.read_text(encoding="utf-8-sig"))
    except (ValidationError, UnicodeError) as exc:
        raise InvalidQuizError("The file is not a valid quiz JSON document.") from exc
    return validate_saved_quiz(quiz).model_dump()


def save_quiz(path: Path, quiz: dict) -> None:
    """Write a portable quiz without overwriting a previous deck."""
    validated = validate_saved_quiz(Quiz.model_validate(quiz))
    # Validate and serialize before creating the file.
    content = validated.model_dump_json(indent=2) + "\n"
    with path.open("x", encoding="utf-8") as output:
        output.write(content)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Generate and practice multiple-choice quizzes.")
    files = parser.add_mutually_exclusive_group()
    files.add_argument("--save", type=Path, metavar="FILE", help="Save the generated quiz, then practice it.")
    files.add_argument("--load", type=Path, metavar="FILE", help="Practice an existing quiz without model calls.")
    args = parser.parse_args(argv)
    try:
        if args.load is not None:
            try:
                quiz = load_quiz(args.load)
            except (OSError, InvalidQuizError) as exc:
                print(f"Could not load quiz: {exc}")
                return 1
            print(f"Loaded {len(quiz['questions'])} question(s) from {args.load}.")
            run_quiz(quiz)
            return 0

        if args.save is not None:
            if args.save.exists():
                print(f"Could not save quiz: {args.save} already exists. Choose a new file.")
                return 1
            if not args.save.parent.is_dir():
                print(f"Could not save quiz: directory {args.save.parent} does not exist.")
                return 1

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

        if args.save is not None:
            try:
                save_quiz(args.save, quiz)
            except (OSError, ValidationError, InvalidQuizError) as exc:
                print(f"Could not save quiz: {exc}")
                return 1
            print(f"Saved quiz to {args.save}.")
        run_quiz(quiz)
        return 0
    except (EOFError, KeyboardInterrupt):
        print("\nQuiz stopped.")
        return 1


if __name__ == "__main__":
    sys.exit(main())

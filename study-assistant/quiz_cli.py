from rag import make_quiz

topic = input("Quiz topic: ")
quiz = make_quiz(topic)
score = 0
letters = "ABCD"

for i, q in enumerate(quiz["questions"], start=1):
    print(f"\nQ{i}. {q['question']}")
    for letter, choice in zip(letters, q["choices"]):
        print(f"  {letter}. {choice}")
    guess = input("Your answer (A-D): ").strip().upper()
    correct = letters[q["answer_index"]]
    if guess == correct:
        score += 1
        print("Correct!")
    else:
        print(f"Wrong, it's {correct}.")
    print("Why:", q["explanation"])

print(f"\nScore: {score}/{len(quiz['questions'])}")
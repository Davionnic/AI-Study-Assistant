from fastapi import FastAPI
from pydantic import BaseModel, Field, field_validator
from rag import ask, make_quiz

app = FastAPI(title="Study Assistant")

MIN_QUIZ_QUESTIONS = 1
MAX_QUIZ_QUESTIONS = 10


class Question(BaseModel):
    question: str = Field(description="Question to answer from your notes")

    @field_validator("question")
    @classmethod
    def question_not_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("question must not be blank")
        return value


class QuizRequest(BaseModel):
    topic: str = Field(description="Topic to quiz on")
    n: int = Field(
        default=3,
        ge=MIN_QUIZ_QUESTIONS,
        le=MAX_QUIZ_QUESTIONS,
        description=f"Number of questions ({MIN_QUIZ_QUESTIONS}-{MAX_QUIZ_QUESTIONS})",
    )

    @field_validator("topic")
    @classmethod
    def topic_not_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("topic must not be blank")
        return value


@app.get("/")
def home():
    return {"status": "ok"}

@app.post("/ask")
def ask_endpoint(body: Question):
    return ask(body.question)

@app.post("/quiz")
def quiz_endpoint(body: QuizRequest):
    return make_quiz(body.topic, body.n)

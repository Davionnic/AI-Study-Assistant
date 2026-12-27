import os

import groq
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field, field_validator
from rag import InvalidQuizError, ask, groq_error_message, has_groq_key, make_quiz

app = FastAPI(title="Study Assistant")

MIN_QUIZ_QUESTIONS = 1
MAX_QUIZ_QUESTIONS = 10
MAX_QUESTION_LENGTH = 1000
MAX_TOPIC_LENGTH = 200


def call_model(func, *args):
    """Run a RAG call and turn Groq failures into clear HTTP errors.

    Without this, a missing or invalid API key, a rate limit, or a Groq outage
    all surfaced as a bare 500 Internal Server Error.
    """
    try:
        return func(*args)
    except groq.AuthenticationError as exc:
        raise HTTPException(status_code=503, detail=groq_error_message(exc))
    except groq.RateLimitError as exc:
        raise HTTPException(status_code=503, detail=groq_error_message(exc))
    except groq.APIConnectionError as exc:  # also covers APITimeoutError
        raise HTTPException(status_code=503, detail=groq_error_message(exc))
    except groq.GroqError as exc:
        status_code = 503 if not has_groq_key() else 502
        raise HTTPException(status_code=status_code, detail=groq_error_message(exc))
    except InvalidQuizError as exc:
        raise HTTPException(status_code=502, detail=str(exc))


class Question(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    question: str = Field(
        max_length=MAX_QUESTION_LENGTH,
        description=f"Question to answer from your notes (up to {MAX_QUESTION_LENGTH} characters)",
    )

    @field_validator("question")
    @classmethod
    def question_not_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("question must not be blank")
        return value


class QuizRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    topic: str = Field(
        max_length=MAX_TOPIC_LENGTH,
        description=f"Topic to quiz on (up to {MAX_TOPIC_LENGTH} characters)",
    )
    n: int = Field(
        default=3,
        strict=True,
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
    return call_model(ask, body.question)

@app.post("/quiz")
def quiz_endpoint(body: QuizRequest):
    return call_model(make_quiz, body.topic, body.n)

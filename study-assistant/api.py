from fastapi import FastAPI
from pydantic import BaseModel
from rag import ask
from rag import ask, make_quiz

app = FastAPI(title = "Study Assistant")

class Question(BaseModel):
    question: str

@app.get("/")
def home():
    return {"status": "ok"}

@app.post("/ask")
def ask_endpoint(body: Question):
    return ask(body.question)

class QuizRequest(BaseModel):
    topic: str
    n: int = 3
@app.post("/quiz")
def quiz_endpoint(body: QuizRequest):
    return make_quiz(body.topic, body.n)
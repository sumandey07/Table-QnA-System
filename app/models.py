from pydantic import BaseModel

class QnARequest(BaseModel):
    question: str

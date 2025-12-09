from typing import Optional

from fastapi import FastAPI
from pydantic import BaseModel
from dotenv import load_dotenv

from .bedrock_client import BedrockClient
from .summarizer import triage_ticket

load_dotenv()

app = FastAPI(
    title="Support Ticket Triage API",
    description=(
        "Simple Bedrock-powered ticket triage "
        "(summary, priority, category, optional embeddings)."
    ),
    version="0.1.0",
)


class TriageRequest(BaseModel):
    ticket_id: str
    subject: str
    body: str
    use_embeddings: Optional[bool] = None  # pode sobrescrever flag global


class TriageResponse(BaseModel):
    ticket_id: str
    summary: str
    priority: str
    category: str
    embedding: Optional[list[float]] = None


bedrock_client = BedrockClient()


@app.post("/triage", response_model=TriageResponse)
def triage(request: TriageRequest) -> TriageResponse:
    """
    Triage de um ticket:
      - resumo
      - prioridade
      - categoria
      - embedding opcional
    """
    use_embeddings_flag = True
    if request.use_embeddings is not None:
        use_embeddings_flag = request.use_embeddings

    result = triage_ticket(
        bedrock_client=bedrock_client,
        ticket_id=request.ticket_id,
        subject=request.subject,
        body=request.body,
        use_embeddings=use_embeddings_flag,
    )

    embedding_vector: Optional[list[float]] = None
    if result.embedding_json:
        try:
            import json

            embedding_vector = json.loads(result.embedding_json)
        except Exception:
            embedding_vector = None

    return TriageResponse(
        ticket_id=result.ticket_id,
        summary=result.summary,
        priority=result.priority,
        category=result.category,
        embedding=embedding_vector,
    )

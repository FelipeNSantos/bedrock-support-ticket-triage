import json
from dataclasses import dataclass
from typing import Dict, Optional

from .bedrock_client import BedrockClient


@dataclass
class TicketResult:
    ticket_id: str
    summary: str
    priority: str
    category: str
    embedding_json: Optional[str] = None


def build_triage_prompt(subject: str, body: str) -> str:
    """
    Prompt para o Titan Text fazer:
      - resumo
      - prioridade
      - categoria

    Forçamos saída em JSON para facilitar parsing.
    """
    ticket_text = f"Subject: {subject}\n\nBody: {body}"
    prompt = f"""
You are an assistant that performs triage for support tickets.

Given the ticket below, you must return a JSON object with:
- "summary": a concise summary in one or two sentences
- "priority": one of ["low", "medium", "high", "critical"]
- "category": a short label like "billing", "technical", "account", "performance", etc.

Respond ONLY with a valid JSON object. Do not include markdown or explanations.

Ticket:
\"\"\"{ticket_text}\"\"\"
"""
    return prompt.strip()


def parse_triage_response(raw_output: str) -> Dict[str, str]:
    """
    Faz o parse do JSON retornado pelo modelo.
    Faz um recorte entre o primeiro '{' e o último '}' para ser resistente a lixo.
    """
    raw_output = raw_output.strip()

    start = raw_output.find("{")
    end = raw_output.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError(f"Could not find JSON object in model output: {raw_output}")

    json_str = raw_output[start : end + 1]
    data = json.loads(json_str)

    summary = data.get("summary", "").strip()
    priority = data.get("priority", "").strip().lower()
    category = data.get("category", "").strip().lower()

    return {
        "summary": summary,
        "priority": priority,
        "category": category,
    }


def triage_ticket(
    bedrock_client: BedrockClient,
    ticket_id: str,
    subject: str,
    body: str,
    use_embeddings: bool = True,
) -> TicketResult:
    """
    Orquestra a triagem de um ticket:
      - monta prompt
      - chama Bedrock (texto)
      - parseia resultado
      - opcionalmente gera embeddings
    """
    prompt = build_triage_prompt(subject=subject, body=body)
    raw_output = bedrock_client.generate_text(prompt)
    parsed = parse_triage_response(raw_output)

    embedding_json: Optional[str] = None
    if use_embeddings:
        emb = bedrock_client.embed_text(
            parsed["summary"],
            dimensions=256,
            normalize=True,
        )
        embedding_json = json.dumps(emb)

    return TicketResult(
        ticket_id=str(ticket_id),
        summary=parsed["summary"],
        priority=parsed["priority"],
        category=parsed["category"],
        embedding_json=embedding_json,
    )

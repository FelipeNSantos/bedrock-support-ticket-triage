import json
import os
from typing import Any, Dict, List, Optional

import boto3
from botocore.exceptions import ClientError
from dotenv import load_dotenv

load_dotenv()


class BedrockClient:
    """
    Wrapper simples para o Amazon Bedrock Runtime:
      - Modelo de texto (Titan Text, por exemplo)
      - Modelo de embeddings (Titan Text Embeddings V2)
    """

    def __init__(
        self,
        region_name: Optional[str] = None,
        text_model_id: Optional[str] = None,
        embedding_model_id: Optional[str] = None,
    ) -> None:
        self.region_name = region_name or os.getenv("AWS_REGION", "us-east-1")
        self.text_model_id = text_model_id or os.getenv("BEDROCK_TEXT_MODEL_ID")
        self.embedding_model_id = embedding_model_id or os.getenv(
            "BEDROCK_EMBEDDING_MODEL_ID"
        )

        if not self.text_model_id:
            raise ValueError("BEDROCK_TEXT_MODEL_ID is required (defina na .env).")

        self._client = boto3.client(
            service_name="bedrock-runtime",
            region_name=self.region_name,
        )

    def generate_text(self, input_text: str) -> str:
        """
        Chama um modelo de texto (ex.: amazon.titan-text-premier-v1:0) via InvokeModel.

        Ajuste o formato do body se o modelo que você habilitar tiver schema diferente.
        """
        body: Dict[str, Any] = {
            "inputText": input_text,
            "textGenerationConfig": {
                "temperature": 0.2,
                "topP": 0.9,
                "maxTokenCount": 512,
                "stopSequences": [],
            },
        }

        try:
            response = self._client.invoke_model(
                modelId=self.text_model_id,
                contentType="application/json",
                accept="application/json",
                body=json.dumps(body),
            )
        except ClientError as e:
            raise RuntimeError(f"Error invoking Bedrock text model: {e}") from e

        response_body = json.loads(response["body"].read())

        # Titan Text costuma devolver em results[0].outputText
        try:
            return response_body["results"][0]["outputText"]
        except (KeyError, IndexError):
            if "outputText" in response_body:
                return response_body["outputText"]
            raise RuntimeError(f"Unexpected response schema: {response_body}")

    def embed_text(
        self,
        text: str,
        dimensions: int = 256,
        normalize: bool = True,
    ) -> List[float]:
        """
        Chama o modelo de embeddings (ex.: amazon.titan-embed-text-v2:0).

        Se o schema de resposta mudar na sua conta, ajuste os campos aqui.
        """
        if not self.embedding_model_id:
            raise ValueError(
                "BEDROCK_EMBEDDING_MODEL_ID is required for embeddings (defina na .env)."
            )

        body: Dict[str, Any] = {
            "inputText": text,
            "dimensions": dimensions,
            "normalize": normalize,
        }

        try:
            response = self._client.invoke_model(
                modelId=self.embedding_model_id,
                contentType="application/json",
                accept="application/json",
                body=json.dumps(body),
            )
        except ClientError as e:
            raise RuntimeError(f"Error invoking Bedrock embedding model: {e}") from e

        response_body = json.loads(response["body"].read())

        # Várias possibilidades conforme versão do modelo/wrapper
        if "embedding" in response_body:
            return response_body["embedding"]

        if "embeddings" in response_body:
            emb = response_body["embeddings"]
            return emb[0] if emb and isinstance(emb[0], list) else emb

        if "embeddingsByType" in response_body:
            by_type = response_body["embeddingsByType"]
            if "float" in by_type:
                return by_type["float"]
            first_key = next(iter(by_type))
            return by_type[first_key]

        raise RuntimeError(f"Unexpected embedding response schema: {response_body}")

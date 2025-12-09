import argparse
import os

import pandas as pd
from dotenv import load_dotenv

from .bedrock_client import BedrockClient
from .summarizer import triage_ticket

load_dotenv()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Support ticket triage using Amazon Bedrock (Titan Text + Embeddings)."
    )
    parser.add_argument(
        "--input",
        required=True,
        help="Path to input CSV (must contain ticket_id, subject, body).",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Path to output CSV with summary/priority/category/embedding_json.",
    )
    parser.add_argument(
        "--no-embeddings",
        action="store_true",
        help="Disable embedding generation even if USE_EMBEDDINGS=true.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    df = pd.read_csv(args.input)

    required_cols = {"ticket_id", "subject", "body"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns in input CSV: {missing}")

    use_embeddings_env = os.getenv("USE_EMBEDDINGS", "true").lower() == "true"
    use_embeddings = use_embeddings_env and not args.no_embeddings

    client = BedrockClient()

    results = []
    for _, row in df.iterrows():
        result = triage_ticket(
            bedrock_client=client,
            ticket_id=row["ticket_id"],
            subject=str(row["subject"]),
            body=str(row["body"]),
            use_embeddings=use_embeddings,
        )
        results.append(result)

    df["summary"] = [r.summary for r in results]
    df["priority"] = [r.priority for r in results]
    df["category"] = [r.category for r in results]
    df["embedding_json"] = [r.embedding_json for r in results]

    df.to_csv(args.output, index=False)
    print(f"Saved triaged tickets to: {args.output}")


if __name__ == "__main__":
    main()

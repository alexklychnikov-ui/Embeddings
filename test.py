from openai import OpenAI
from dotenv import load_dotenv
import os

load_dotenv()


def get_embedding(text: str):
    api_key = os.getenv("PROXY_API_KEY")
    if not api_key:
        raise RuntimeError("PROXY_API_KEY is not set in .env")

    client = OpenAI(
        base_url="https://api.proxyapi.ru/openai/v1",
        api_key=api_key,
    )

    model = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
    response = client.embeddings.create(
        input=text,
        model=model,
    )

    return response.data[0].embedding


if __name__ == "__main__":
    emb = get_embedding("Your text string goes here")
    print(emb)  # полный вектор
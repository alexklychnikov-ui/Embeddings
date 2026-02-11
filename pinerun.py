import os

from dotenv import load_dotenv
from pine import PineconeVectorClient
from test import get_embedding

load_dotenv()


def demo():
    index_name = os.getenv("PINECONE_INDEX_NAME", "demo-embeddings")
    client = PineconeVectorClient(
        index_name=index_name,
        dimension=1536,          # размерность модели text-embedding-3-small
        namespace="demo",
        api_key_env="PYNECONE_API_KEY",
    )

    # 2. Строим эмбеддинги (используем твой OpenAI-клиент)
    text1 = "Пицца пепперони"
    text2 = "Чизбургер с говядиной"
    v1 = get_embedding(text1)
    v2 = get_embedding(text2)

    # 3. Записываем в индекс
    client.upsert_vector("item-1", v1, {"text": text1, "type": "food"})
    client.upsert_vector("item-2", v2, {"text": text2, "type": "food"})

    # 4. Ищем ближайшие к запросу
    query_vec = get_embedding("Что-то про пиццу с салями")
    matches = client.query_by_vector(query_vec, top_k=2)

    print("Matches:")
    for m in matches:
        print(m["id"], m["score"], m.get("metadata"))

    # 5. Пробное чтение / удаление
    fetched = client.fetch_vector("item-1")
    print("Fetched:", fetched is not None)

    client.delete_vector("item-2")


if __name__ == "__main__":
    demo()
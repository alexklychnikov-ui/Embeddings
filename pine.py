import os
import re
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec


class PineconeVectorClient:
    """
    Клиент для работы с векторной БД Pinecone: подключение, запись, чтение,
    поиск и удаление векторов.

    Args:
        index_name (str): Имя индекса Pinecone.
        dimension (int): Размерность векторов (длина списка float).
        namespace (str, optional): Namespace внутри индекса. По умолчанию "default".
        api_key_env (str, optional): Имя переменной окружения с API‑ключом Pinecone.
            По умолчанию "PYNECONE_API_KEY".
        cloud (str, optional): Облако Pinecone (например, "aws"). По умолчанию "aws".
        region (str, optional): Регион Pinecone (например, "us-east-1").
            По умолчанию "us-east-1".

    Raises:
        RuntimeError: Если API‑ключ Pinecone не найден в переменной окружения.
    """

    def __init__(
        self,
        index_name: str,
        dimension: int,
        namespace: str = "default",
        api_key_env: str = "PYNECONE_API_KEY",
        cloud: str = "aws",
        region: str = "us-east-1",
    ) -> None:
        load_dotenv()

        api_key = os.getenv(api_key_env)
        if not api_key:
            raise RuntimeError(f"{api_key_env} is not set in environment/.env")

        self._pc = Pinecone(api_key=api_key)
        self.index_name = self._sanitize_index_name(index_name)
        self.namespace = namespace
        self.dimension = dimension
        self.cloud = cloud
        self.region = region

        self._ensure_index()
        self._index = self._pc.Index(self.index_name)

    @staticmethod
    def _sanitize_index_name(name: str) -> str:
        """Pinecone допускает только a-z, 0-9 и '-'."""
        s = re.sub(r"[^a-z0-9-]", "-", name.lower())
        return re.sub(r"-+", "-", s).strip("-") or "default-index"

    def _ensure_index(self) -> None:
        """
        Создаёт индекс, если он ещё не существует.

        Использует serverless‑режим по умолчанию.
        """
        existing = {idx["name"] for idx in self._pc.list_indexes()}
        if self.index_name in existing:
            return

        self._pc.create_index(
            name=self.index_name,
            dimension=self.dimension,
            metric="cosine",
            spec=ServerlessSpec(cloud=self.cloud, region=self.region),
        )

    def upsert_vector(
        self,
        vector_id: str,
        values: List[float],
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """
        Записывает (создаёт или обновляет) один вектор в Pinecone.

        Args:
            vector_id (str): Уникальный идентификатор вектора.
            values (List[float]): Список чисел float длиной `dimension`.
            metadata (Dict[str, Any], optional): Дополнительные метаданные (любые JSON‑совместимые).

        Returns:
            None
        """
        self._index.upsert(
            vectors=[
                {
                    "id": vector_id,
                    "values": values,
                    "metadata": metadata or {},
                }
            ],
            namespace=self.namespace,
        )

    def fetch_vector(self, vector_id: str) -> Optional[Dict[str, Any]]:
        """
        Читает один вектор по идентификатору.

        Args:
            vector_id (str): Идентификатор вектора.

        Returns:
            Optional[Dict[str, Any]]: Словарь с полями "id", "values", "metadata",
            либо None, если вектор не найден.
        """
        result = self._index.fetch(ids=[vector_id], namespace=self.namespace)
        vectors = result.vectors or {}
        return vectors.get(vector_id)

    def query_by_vector(
        self,
        vector: List[float],
        top_k: int = 10,
        include_values: bool = False,
        include_metadata: bool = True,
        filter: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Поиск ближайших векторов по входному вектору.

        Args:
            vector (List[float]): Вектор запроса.
            top_k (int, optional): Количество ближайших соседей. По умолчанию 10.
            include_values (bool, optional): Включать ли значения векторов в ответ.
                По умолчанию False.
            include_metadata (bool, optional): Включать ли метаданные в ответ.
                По умолчанию True.
            filter (Dict[str, Any], optional): Фильтр по метаданным (Pinecone filter expr).

        Returns:
            List[Dict[str, Any]]: Список совпадений, каждое совпадение содержит
            как минимум поля "id" и "score", а опционально "values" и "metadata".
        """
        payload = {
            "namespace": self.namespace,
            "vector": vector,
            "top_k": top_k,
            "include_values": include_values,
            "include_metadata": include_metadata,
        }
        if filter is not None:
            payload["filter"] = filter
        response = self._index.query(**payload)
        return response.matches or []

    def delete_vector(self, vector_id: str) -> None:
        """
        Удаляет вектор по идентификатору.

        Args:
            vector_id (str): Идентификатор вектора.

        Returns:
            None
        """
        self._index.delete(ids=[vector_id], namespace=self.namespace)


__all__ = ["PineconeVectorClient"]
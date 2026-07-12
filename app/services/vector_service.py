import uuid

from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    FilterSelector,
    MatchValue,
    VectorParams,
)

from app.config.constants import COLLECTION_NAME, TOP_K
from app.services.gemini_embeddings import GeminiEmbeddings


class VectorService:
    """
    Handles all vector database operations.
    """

    def __init__(self):

        self.client = QdrantClient(
            path="data/qdrant"
        )

        self.embeddings = GeminiEmbeddings()

        self._create_collection()

        self.vector_store = QdrantVectorStore(
            client=self.client,
            collection_name=COLLECTION_NAME,
            embedding=self.embeddings,
        )

    def _create_collection(self):
        """
        Create collection if it doesn't exist.
        """

        collections = self.client.get_collections().collections

        collection_names = [
            collection.name
            for collection in collections
        ]

        if COLLECTION_NAME in collection_names:
            return

        sample_vector = self.embeddings.embed_query(
            "hello world"
        )

        self.client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(
                size=len(sample_vector),
                distance=Distance.COSINE,
            ),
        )

    def add_documents(
        self,
        documents,
    ):
        """
        Add LangChain documents into Qdrant.
        """

        ids = []

        for index, document in enumerate(documents):

            video_id = document.metadata["video_id"]

            point_id = str(
                uuid.uuid5(
                    uuid.NAMESPACE_URL,
                    f"{video_id}_{index}"
                )
            )

            ids.append(point_id)

        self.vector_store.add_documents(
            documents=documents,
            ids=ids,
        )

    def get_retriever(
        self,
        k: int = TOP_K,
    ):
        """
        Retriever across all indexed videos.
        """

        return self.vector_store.as_retriever(
            search_type="similarity",
            search_kwargs={
                "k": k,
            },
        )

    def get_video_retriever(
        self,
        video_id: str,
        k: int = TOP_K,
    ):
        """
        Retriever restricted to a single video.
        """

        qdrant_filter = Filter(
            must=[
                FieldCondition(
                    key="video_id",
                    match=MatchValue(
                        value=video_id,
                    ),
                )
            ]
        )

        return self.vector_store.as_retriever(
            search_type="similarity",
            search_kwargs={
                "k": k,
                "filter": qdrant_filter,
            },
        )

    def delete_video(
        self,
        video_id: str,
    ):
        """
        Delete all chunks belonging to one video.
        """

        qdrant_filter = Filter(
            must=[
                FieldCondition(
                    key="video_id",
                    match=MatchValue(
                        value=video_id,
                    ),
                )
            ]
        )

        self.client.delete(
            collection_name=COLLECTION_NAME,
            points_selector=FilterSelector(
                filter=qdrant_filter,
            ),
        )
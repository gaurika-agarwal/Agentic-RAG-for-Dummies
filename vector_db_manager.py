import config
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore, FastEmbedSparse, RetrievalMode
from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels

class VectorDbManager:
    __client: QdrantClient
    __dense_embeddings: HuggingFaceEmbeddings
    __sparse_embeddings: FastEmbedSparse
    def __init__(self):
        self.__client = QdrantClient(path=config.QDRANT_DB_PATH)
        # Initialize dense embeddings, but degrade gracefully if unavailable
        try:
            self.__dense_embeddings = HuggingFaceEmbeddings(model_name=config.DENSE_MODEL)
        except Exception as e:
            print(f"Warning: Dense embeddings unavailable ({e}). Falling back to sparse-only retrieval.")
            self.__dense_embeddings = None
        self.__sparse_embeddings = FastEmbedSparse(model_name=config.SPARSE_MODEL)

    def create_collection(self, collection_name):
        if not self.__client.collection_exists(collection_name):
            print(f"Creating collection: {collection_name}...")
            if self.__dense_embeddings is not None:
                dense_size = len(self.__dense_embeddings.embed_query("test"))
                self.__client.create_collection(
                    collection_name=collection_name,
                    vectors_config=qmodels.VectorParams(size=dense_size, distance=qmodels.Distance.COSINE),
                    sparse_vectors_config={config.SPARSE_VECTOR_NAME: qmodels.SparseVectorParams()},
                )
            else:
                # Sparse-only collection
                self.__client.create_collection(
                    collection_name=collection_name,
                    sparse_vectors_config={config.SPARSE_VECTOR_NAME: qmodels.SparseVectorParams()},
                )
            print(f"✓ Collection created: {collection_name}")
        else:
            print(f"✓ Collection already exists: {collection_name}")

    def delete_collection(self, collection_name):
        try:
            if self.__client.collection_exists(collection_name):
                print(f"Removing existing Qdrant collection: {collection_name}")
                self.__client.delete_collection(collection_name)
        except Exception as e:
            print(f"Warning: could not delete collection {collection_name}: {e}")

    def get_collection(self, collection_name) -> QdrantVectorStore:
        try:
            if self.__dense_embeddings is not None:
                return QdrantVectorStore(
                    client=self.__client,
                    collection_name=collection_name,
                    embedding=self.__dense_embeddings,
                    sparse_embedding=self.__sparse_embeddings,
                    retrieval_mode=RetrievalMode.HYBRID,
                    sparse_vector_name=config.SPARSE_VECTOR_NAME,
                )
            else:
                return QdrantVectorStore(
                    client=self.__client,
                    collection_name=collection_name,
                    embedding=None,
                    sparse_embedding=self.__sparse_embeddings,
                    retrieval_mode=RetrievalMode.SPARSE,
                    sparse_vector_name=config.SPARSE_VECTOR_NAME,
                )
        except Exception as e:
            print(f"Unable to get collection {collection_name}: {e}")
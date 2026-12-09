from llama_index.core import Document, VectorStoreIndex
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

from rag_frameworks_comparison.config import EMBEDDING_MODEL, RetrieverConfig
from rag_frameworks_comparison.retrievers.base import BaseNativeRetriever


class NativeLlamaRetriver(BaseNativeRetriever):
    def __init__(self, docs: list[dict], dataset: str):
        super().__init__(docs, dataset)
        llama_docs = [
            Document(text=d["text"], metadata={"title": d["title"]}) for d in docs
        ]
        self.embed_model = HuggingFaceEmbedding(model_name=EMBEDDING_MODEL)
        # from_documents automatically splits documents into chunks
        self.index = VectorStoreIndex.from_documents(
            documents=llama_docs, embed_model=self.embed_model, show_progress=True
        )
        self.retriever = self.index.as_retriever(similarity_top_k=RetrieverConfig.K)

    def retrieve(self, query: str, k: int) -> list[str]:
        nodes = self.retriever.retrieve(query)
        titles = []
        seen = set()
        for node in nodes:
            title = node.metadata["title"]
            if title not in seen:
                seen.add(title)
                titles.append(title)
                if len(titles) == k:
                    break
        return titles

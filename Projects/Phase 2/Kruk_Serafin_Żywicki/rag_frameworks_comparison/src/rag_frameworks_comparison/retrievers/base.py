from abc import ABC, abstractmethod

from rag_frameworks_comparison.evaluate import MyEmbeddings


class BaseRetriever(ABC):
    def __init__(self, embeds: MyEmbeddings, dataset: str):
        self.chunk_embeds = embeds.chunk_embeds
        self.query_embeds = embeds.query_embeds
        self.dataset = dataset

    @abstractmethod
    def retrieve(self, query_idx: int, k: int) -> list[int]: ...


class BaseNativeRetriever(ABC):
    def __init__(self, docs: list[dict], dataset: str):
        self.docs = docs 
        self.dataset = dataset

    @abstractmethod
    def retrieve(self, query: str, k: int) -> list[str]: ...
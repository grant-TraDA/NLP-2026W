import numpy as np
import torch

from sklearn.base import BaseEstimator, TransformerMixin
from transformers import AutoTokenizer, AutoModel

_XLM_MODEL_CACHE = {}


def get_xlm_model(model_name="xlm-roberta-base", device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    cache_key = (model_name, device)

    if cache_key not in _XLM_MODEL_CACHE:
        print(f"Loading {model_name} on {device}...")

        tokenizer = AutoTokenizer.from_pretrained(model_name)

        model = AutoModel.from_pretrained(model_name).to(device)
        model.eval()

        _XLM_MODEL_CACHE[cache_key] = {
            "tokenizer": tokenizer,
            "model": model,
            "device": device
        }

    return _XLM_MODEL_CACHE[cache_key]


class XLMEmbeddingVectorizer(BaseEstimator, TransformerMixin):

    def __init__(
            self,
            model_name="xlm-roberta-base",
            batch_size=8,
            max_length=160,
            device=None
    ):
        self.model_name = model_name
        self.batch_size = batch_size
        self.max_length = max_length
        self.device = device

    def fit(self, X, y=None):

        self.backend_ = get_xlm_model(
            model_name=self.model_name,
            device=self.device
        )

        return self

    def transform(self, X):

        backend = get_xlm_model(
            model_name=self.model_name,
            device=self.device
        )

        tokenizer = backend["tokenizer"]
        model = backend["model"]
        device = backend["device"]

        X_list = list(X)

        if len(X_list) == 0:
            return np.empty((0, model.config.hidden_size))

        embeddings = []

        model.eval()

        with torch.inference_mode():

            for i in range(0, len(X_list), self.batch_size):
                batch_texts = X_list[i:i + self.batch_size]

                inputs = tokenizer(
                    batch_texts,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt"
                ).to(device)

                outputs = model(**inputs)

                attention_mask = inputs["attention_mask"].unsqueeze(-1)
                token_embeddings = outputs.last_hidden_state

                sum_embeddings = torch.sum(
                    token_embeddings * attention_mask,
                    dim=1
                )

                sum_mask = torch.clamp(
                    attention_mask.sum(dim=1),
                    min=1e-9
                )

                mean_pooled = (
                        sum_embeddings / sum_mask
                ).cpu().numpy()

                embeddings.append(mean_pooled)

        return np.vstack(embeddings)

from haystack.document_stores.in_memory import InMemoryDocumentStore
from haystack.components.retrievers.in_memory import InMemoryBM25Retriever
from haystack.components.builders import ChatPromptBuilder
from haystack.dataclasses import ChatMessage
from haystack_integrations.components.generators.huggingface_api import HuggingFaceAPIChatGenerator
from haystack import Pipeline
from haystack import Document

# this code uses the HuggingFace API so in order to run it you need a key and some tokens on your account
# I paid like 5$ for way more tokens than are needed here but it's not strictly necessary
# you can also run Ollama locally and use it with the OllamaChatGenerator
# it's probably the best option but I ran out of disk space [*]

# also be careful to install the 'haystack-ai package', not 'haystack'

def rag_pipeline(documents, top_matching=5):

    doc_store = InMemoryDocumentStore()
    doc_store.write_documents(documents)

    retriever = InMemoryBM25Retriever(document_store=doc_store, top_k=top_matching)

    # sys_message = ChatMessage.from_system("You're a scientific QA assistant. Please answer very concisely - make the answer as short as possible. Please base your answers only on the provided context. If the answer is missing, say that the context is insufficient.")
    
    # testing with an llm generated prompt lol - gives better results actually hahah
    sys_message = ChatMessage.from_system(
            """You are an extractive scientific QA assistant for the QASPER dataset.
                Rules:
                1. Output ONLY the shortest possible answer phrase, entity, number, or "Yes" / "No".
                2. NEVER write full sentences, explanations, or lead-in phrases (do NOT write "Based on the context...", "The authors used...", or "The answer is...").
                3. Keep answers under 10 words whenever possible.
                4. Rely strictly on the provided context. Only if the answer cannot be inferred at all, output exactly: Insufficient context

                Examples:
                Question: Which stock market sector achieved the best performance?
                Answer: Energy

                Question: What evaluation metrics were used?
                Answer: Precision, recall, and F1 score

                Question: Did the authors pre-train the model from scratch?
                Answer: Yes

                Question: What learning rate was used during fine-tuning?
                Answer: Insufficient context""")
    
    user_message = ChatMessage.from_user(
        """
            Context:
            {% for doc in documents %}
            Source ({{ loop.index }}): {{ doc.meta.title }}
                {{ doc.content }}
            {% endfor %}

            Question: {{ question }}
            Answer:
        """
    )

    template = [ sys_message, user_message ]
    prompt_builder = ChatPromptBuilder(template=template, required_variables="*")

    # change the definition below to use Ollama
    llm = HuggingFaceAPIChatGenerator(
        api_type="serverless_inference_api",
        api_params={"model": "Qwen/Qwen3.5-9B"},
        generation_kwargs={"max_tokens": 128, "temperature": 0.0},
    )

    pipeline = Pipeline()
    pipeline.add_component("retriever", retriever)
    pipeline.add_component("prompt_builder", prompt_builder)
    pipeline.add_component("llm", llm)

    pipeline.connect("retriever.documents", "prompt_builder.documents")
    pipeline.connect("prompt_builder.prompt", "llm.messages")


    return pipeline


if __name__ == "__main__":

    sample_docs = [
        Document(content="QASPER is a dataset of 5,049 questions over NLP papers.", meta={"title": "QASPER Paper"}),
        Document(content="HotpotQA contains multi-hop Wikipedia questions.", meta={"title": "HotpotQA Paper"}),
    ]

    pipe = rag_pipeline(sample_docs, top_matching=1)
    q = "How many questions are in QASPER?"
    result = pipe.run({
        "retriever": {"query": q},
        "prompt_builder": {"question": q},
    })
    print(result["llm"]["replies"][0].text)
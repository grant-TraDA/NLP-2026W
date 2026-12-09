# When does a RAG framework actually matter?

## Prerequisites and setup
1. Install `uv` and clone the repository:
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
git clone https://github.com/krukj/rag-frameworks-comparison.git
cd rag-frameworks-comparison
```
2. Install project dependencies:
```bash
uv sync
```
3. Create `.env` file based on `.env.template`
## Before running experiments
1. Run `data_prep.py` to load HotpotQA dataset, chunk it and save into a directory:
```bash
uv run python -m rag_frameworks_comparison.data_prep
```
2. Create embeddings of documents and questions:
```bash
uv run python -m rag_frameworks_comparison.embedding
```
## Running an experiment
1. Complete [Before running experiments](#before-running-experiments)
2. See which datasets and frameworks are available by running 
    ```bash
    uv run pythom -m rag_frameworks_comparison.run_evaluation --help
    ```  
    After choosing one of the datasets run (choosing framework is optional - runs all frameworks at default):
    1. For controlled experiment:
    ```bash
    uv run pythom -m rag_frameworks_comparison.run_evaluation --mode controlled -d {dataset} -fr {framework}
    ```
    2. For experiment with native setups:
    ```bash
    uv run pythom -m rag_frameworks_comparison.run_evaluation --mode native -d {dataset} -fr {framework}
    ```

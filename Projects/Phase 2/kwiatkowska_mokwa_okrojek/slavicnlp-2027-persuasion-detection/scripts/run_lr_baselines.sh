#!/bin/bash
#SBATCH -J lr_baselines                  # Nazwa zadania w kolejce
#SBATCH -A 19-stud-2627-z                # Konto rozliczeniowe
#SBATCH -p student                       # Partycja
#SBATCH --time=12:00:00                  # TF-IDF: minuty; XLM-R features: embeddingi na GPU (najdłuższa część)
#SBATCH --gres=gpu:1                     # 1 karta GPU (potrzebna dla xlm_features)
#SBATCH --cpus-per-task=4                # 4 wątki CPU
#SBATCH --mem=64G                        # 64 GB RAM
#SBATCH -o logs/lr_baselines_%j.out      # Standardowe wyjście
#SBATCH -e logs/lr_baselines_%j.err      # Błędy

# Baseline'y z regresją logistyczną: TF-IDF i XLM-R features, ST1 i ST2, wszystkie seedy w jednym zadaniu.
# Wyniki: ../results/{detection,classification}_{tfidf,xlm_features}/seed_<S>/
#   sbatch run_lr_baselines.sh
#   sbatch --export=ALL,FEATURES="tfidf",TASKS="detection",SEEDS="42" run_lr_baselines.sh

cd "$SLURM_SUBMIT_DIR" || exit 1
mkdir -p logs

source ../venv/bin/activate
export PYTHONPATH="$SLURM_SUBMIT_DIR/..:$PYTHONPATH"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

# Domyślnie tylko seed 42: TF-IDF i XLM-R features + LogReg są deterministyczne (lbfgs ignoruje random_state,
# enkoder zamrożony), więc kolejne seedy dają identyczne wyniki. Więcej seedów: --export=ALL,SEEDS="42 43 44"
SEEDS="${SEEDS:-42}"
FEATURES="${FEATURES:-tfidf xlm_features}"
TASKS="${TASKS:-detection classification}"

python3 run_lr_baselines.py --seeds $SEEDS --features $FEATURES --tasks $TASKS

# run it from scripts/ on eden

#!/bin/bash
#SBATCH -J xlm_cls_v1                    # Nazwa zadania w kolejce
#SBATCH -A 19-stud-2627-z                # Konto rozliczeniowe
#SBATCH -p student                       # Partycja (limit 24 h)
#SBATCH --time=24:00:00                  # V1: 10 epok bez early stopping, 9 modeli na seed + strojenie progów
#SBATCH --gres=gpu:1                     # 1 karta GPU
#SBATCH --cpus-per-task=4                # 4 wątki CPU
#SBATCH --mem=64G                        # 64 GB RAM
#SBATCH -o logs/cls_v1_%j.out            # Standardowe wyjście
#SBATCH -e logs/cls_v1_%j.err            # Błędy

# ST2, XLM-R fine-tuning V1 (oryginalny kod) + progi per etykieta (adjusted_th.py), wszystkie seedy w jednym zadaniu.
# Wyniki: ../results/classification_xlm_finetune/seed_<S>/
#   evaluations.csv (próg 0.3), evaluation_adjusted_th.csv, learned_thresholds.csv, models/
#   sbatch run_class_v1.sh
#   sbatch --export=ALL,SEEDS="44" run_class_v1.sh    # tylko brakujący seed

cd "$SLURM_SUBMIT_DIR" || exit 1
mkdir -p logs

source ../venv/bin/activate
export PYTHONPATH="$SLURM_SUBMIT_DIR/..:$PYTHONPATH"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

SEEDS="${SEEDS:-42 43 44}"

python3 run_v1.py --task classification --seeds $SEEDS

# run it from scripts/ on eden

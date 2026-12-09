#!/bin/bash
#SBATCH -J xlm_cls_v2_bce                # Nazwa zadania w kolejce
#SBATCH -A 19-stud-2627-z                # Konto rozliczeniowe
#SBATCH -p student                       # Partycja
#SBATCH --time=08:00:00                  # ~30-45 min na seed (9 modeli, early stopping)
#SBATCH --gres=gpu:1                     # 1 karta GPU
#SBATCH --cpus-per-task=4                # 4 wątki CPU
#SBATCH --mem=64G                        # 64 GB RAM
#SBATCH -o logs/cls_v2_bce_%j.out        # Standardowe wyjście
#SBATCH -e logs/cls_v2_bce_%j.err        # Błędy i paski postępu

cd "$SLURM_SUBMIT_DIR" || exit 1
mkdir -p logs

source ../venv/bin/activate
export PYTHONPATH="$SLURM_SUBMIT_DIR/..:$PYTHONPATH"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

# Seedy można nadpisać: sbatch --export=ALL,SEEDS="42" run_class_v2.sh
SEEDS="${SEEDS:-42 43 44}"

# BCE (bez wag) + wszystkie pozostałe poprawki V2
python3 run_class_v2.py --seeds $SEEDS

# Opcjonalna ablacja: ważone BCE (sqrt(neg/pos), przycięte do 10)
# python3 run_class_v2.py --seeds $SEEDS --pos_weight sqrt \
#   --output_dir ../results/classification_xlm_finetune_v2_bce_sqrtw

# run it from scripts/ on eden

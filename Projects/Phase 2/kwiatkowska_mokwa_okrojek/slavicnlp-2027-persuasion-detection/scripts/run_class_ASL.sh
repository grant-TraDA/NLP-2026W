#!/bin/bash
#SBATCH -J xlm_cls_v2_asl                # Nazwa zadania w kolejce
#SBATCH -A 19-stud-2627-z                # Konto rozliczeniowe
#SBATCH -p student                       # Partycja
#SBATCH --time=08:00:00                  # ~30-45 min na seed (9 modeli, early stopping)
#SBATCH --gres=gpu:1                     # 1 karta GPU
#SBATCH --cpus-per-task=4                # 4 wątki CPU
#SBATCH --mem=64G                        # 64 GB RAM
#SBATCH -o logs/cls_v2_asl_%j.out        # Standardowe wyjście
#SBATCH -e logs/cls_v2_asl_%j.err        # Błędy i paski postępu

cd "$SLURM_SUBMIT_DIR" || exit 1
mkdir -p logs

source ../venv/bin/activate
export PYTHONPATH="$SLURM_SUBMIT_DIR/..:$PYTHONPATH"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

# Te same seedy co w run_class_v2.sh -> wyniki porównywalne parami
SEEDS="${SEEDS:-42 43 44}"

# ASL (gamma_pos=0, gamma_neg=4, clip=0.05); reszta ustawień identyczna jak w run_class_v2.py
python3 run_class_ASL.py --seeds $SEEDS

# run it from scripts/ on eden

#!/bin/bash
#SBATCH -J xlm_det_v2                    # Nazwa zadania w kolejce
#SBATCH -A 19-stud-2627-z                # Konto rozliczeniowe
#SBATCH -p student                       # Partycja
#SBATCH --time=08:00:00                  # ~30-45 min na seed (9 modeli, early stopping)
#SBATCH --gres=gpu:1                     # 1 karta GPU
#SBATCH --cpus-per-task=4                # 4 wątki CPU
#SBATCH --mem=64G                        # 64 GB RAM
#SBATCH -o logs/det_v2_%j.out            # Standardowe wyjście
#SBATCH -e logs/det_v2_%j.err            # Błędy i paski postępu

cd "$SLURM_SUBMIT_DIR" || exit 1
mkdir -p logs

source ../venv/bin/activate
export PYTHONPATH="$SLURM_SUBMIT_DIR/..:$PYTHONPATH"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

# Te same seedy co w run_class_v2.sh / run_class_ASL.sh -> ST1 łączy pary modeli z tym samym seedem
# Nadpisanie: sbatch --export=ALL,SEEDS="42" run_det_v2.sh
SEEDS="${SEEDS:-42 43 44}"

# Metryka wyboru epoki i progu (ST1), wyniki zawsze w ../results/detection_xlm_finetune_v2/seed_<S>/:
#   positive (domyślnie) -> F1 klasy pozytywnej (oficjalna metryka ST1)
#   macro                -> Macro-F1 po klasach 0/1 (jak w pierwszych wynikach V2)
#   sbatch --export=ALL,ST1_METRIC=macro run_det_v2.sh
ST1_METRIC="${ST1_METRIC:-positive}"
if [ "$ST1_METRIC" = "macro" ]; then SEL="macro_f1_tuned"; else SEL="pos_f1_tuned"; fi

python3 run_det_v2.py --seeds $SEEDS --selection_metric "$SEL"

# run it from scripts/ on eden

#!/bin/bash
#SBATCH -J st1_v2                        # Nazwa zadania w kolejce
#SBATCH -A 19-stud-2627-z                # Konto rozliczeniowe
#SBATCH -p student                       # Partycja
#SBATCH --time=04:00:00                  # tylko inferencja: ~20-40 min na seed
#SBATCH --gres=gpu:1                     # 1 karta GPU
#SBATCH --cpus-per-task=4                # 4 wątki CPU
#SBATCH --mem=64G                        # 64 GB RAM
#SBATCH -o logs/st1_v2_%j.out            # Standardowe wyjście
#SBATCH -e logs/st1_v2_%j.err            # Błędy

# Reguły ST1 na modelach V2: (a)/(b)/(c), Selective OR, Probability Blending (max, noisy-OR).
# Wymaga wcześniej ukończonych: run_det_v2.sh oraz run_class_v2.sh (lub run_class_ASL.sh) dla tych samych seedów.
# Modele V2 są rozpoznawane automatycznie (v2_meta.json) i wczytywane z dostrojonymi progami,
# dlatego NIE podajemy --thresholds_path.
#
#   sbatch run_st1_v2.sh                                          # klasyfikator V2 BCE, seedy 42 43 44
#   sbatch --export=ALL,CLS_VARIANT=asl run_st1_v2.sh             # klasyfikator V2 ASL
#   sbatch --export=ALL,SEEDS="42",CLS_VARIANT=bce run_st1_v2.sh  # jeden seed

cd "$SLURM_SUBMIT_DIR" || exit 1
mkdir -p logs

source ../venv/bin/activate
export PYTHONPATH="$SLURM_SUBMIT_DIR/..:$PYTHONPATH"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

SEEDS="${SEEDS:-42 43 44}"
CLS_VARIANT="${CLS_VARIANT:-bce}"   # bce | asl

# ST1_METRIC: metryka strojenia tau (selective OR) i (alpha, tau) (blending) na valid
#   positive (domyślnie) -> F1 klasy pozytywnej (oficjalna metryka ST1)
#   macro                -> Macro-F1 (jak w pierwszych wynikach V2)
# Ustaw tę samą wartość co dla run_det_v2.sh.
ST1_METRIC="${ST1_METRIC:-positive}"   # positive | macro

for SEED in $SEEDS; do
  DET_DIR="../results/detection_xlm_finetune_v2/seed_${SEED}/models"
  CLS_DIR="../results/classification_xlm_finetune_v2_${CLS_VARIANT}/seed_${SEED}/models"
  OUT="../results/st1_v2_${CLS_VARIANT}/seed_${SEED}"
  echo "=================== ST1 V2 | cls=${CLS_VARIANT} | metric=${ST1_METRIC} | seed=${SEED} ==================="

  # 1. Reguły (a) detektor, (b) z ST2, (c) a OR b -- progi z modeli V2
  python3 detection_variation.py \
    --det_models_dir "$DET_DIR" \
    --cls_models_dir "$CLS_DIR" \
    --output_dir "$OUT/rules" \
    --model_type xlm_finetune \
    --seed "$SEED"

  # 2. Selective OR (korzysta z predykcji detektora z kroku 1)
  python3 evaluate_selective_or.py \
    --cls_models_dir "$CLS_DIR" \
    --existing_predictions_npz "$OUT/rules/predictions_abc.npz" \
    --output_dir "$OUT/selective_or" \
    --select_metric "$ST1_METRIC" \
    --model_type xlm_finetune \
    --seed "$SEED"

  # 3. Probability Blending: max-pooling i noisy-OR
  for AGG in max noisy_or; do
    python3 evaluate_prob_blending.py \
      --det_models_dir "$DET_DIR" \
      --cls_models_dir "$CLS_DIR" \
      --output_dir "$OUT/prob_blending" \
      --select_metric "$ST1_METRIC" \
      --model_type xlm_finetune \
      --agg_method "$AGG" \
      --seed "$SEED"
  done
done

# run it from scripts/ on eden

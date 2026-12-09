#!/bin/bash
#SBATCH -J st1_v1                        # Nazwa zadania w kolejce
#SBATCH -A 19-stud-2627-z                # Konto rozliczeniowe
#SBATCH -p student                       # Partycja
#SBATCH --time=12:00:00                  # tylko inferencja: ~40-60 min na seed
#SBATCH --gres=gpu:1                     # 1 karta GPU
#SBATCH --cpus-per-task=4                # 4 wątki CPU
#SBATCH --mem=64G                        # 64 GB RAM
#SBATCH -o logs/st1_v1_%j.out            # Standardowe wyjście
#SBATCH -e logs/st1_v1_%j.err            # Błędy

# Reguły ST1 na modelach V1, wszystkie seedy w jednym zadaniu (te same foldery co dawniej, z podfolderem seed_<S>):
#   st1_rules_xlm_finetune/seed_<S>/        (a)/(b)/(c), klasyfikator z progami z adjusted_th.py
#   st1_rules_xlm_finetune_th03/seed_<S>/   (a)/(b)/(c), klasyfikator z progiem 0.3
#   st1_selective_or_xlm_finetune/seed_<S>/
#   st1_prob_blending_xlm_finetune/seed_<S>/  (max, noisy-OR)
# Wymaga ukończonych run_det_v1.sh i run_class_v1.sh dla tych samych seedów.
#
# ST1_METRIC: metryka strojenia tau (selective OR) i (alpha, tau) (blending) na valid
#   positive (domyślnie) -> F1 klasy pozytywnej (oficjalna metryka ST1)
#   macro                -> Macro-F1 (jak w oryginalnych wynikach V1)
#   sbatch run_st1_v1.sh
#   sbatch --export=ALL,SEEDS="42" run_st1_v1.sh

cd "$SLURM_SUBMIT_DIR" || exit 1
mkdir -p logs

source ../venv/bin/activate
export PYTHONPATH="$SLURM_SUBMIT_DIR/..:$PYTHONPATH"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

SEEDS="${SEEDS:-42 43 44}"
ST1_METRIC="${ST1_METRIC:-positive}"   # positive | macro

for SEED in $SEEDS; do
  DET_DIR="../results/detection_xlm_finetune/seed_${SEED}/models"
  CLS_RUN="../results/classification_xlm_finetune/seed_${SEED}"
  RULES="../results/st1_rules_xlm_finetune/seed_${SEED}"
  echo "=================== ST1 V1 | metric=${ST1_METRIC} | seed=${SEED} ==================="

  # 1. Reguły (a)/(b)/(c) z progami ST2 strojonymi na valid (adjusted_th.py)
  python3 detection_variation.py \
    --det_models_dir "$DET_DIR" \
    --cls_models_dir "$CLS_RUN/models" \
    --output_dir "$RULES" \
    --model_type xlm_finetune \
    --thresholds_path "$CLS_RUN/learned_thresholds.csv" \
    --seed "$SEED"

  # 2. Reguły (a)/(b)/(c) z progiem ST2 = 0.3 (bez --thresholds_path)
  python3 detection_variation.py \
    --det_models_dir "$DET_DIR" \
    --cls_models_dir "$CLS_RUN/models" \
    --output_dir "../results/st1_rules_xlm_finetune_th03/seed_${SEED}" \
    --model_type xlm_finetune \
    --seed "$SEED"

  # 3. Selective OR (korzysta z predykcji detektora z kroku 1)
  python3 evaluate_selective_or.py \
    --cls_models_dir "$CLS_RUN/models" \
    --existing_predictions_npz "$RULES/predictions_abc.npz" \
    --output_dir "../results/st1_selective_or_xlm_finetune/seed_${SEED}" \
    --select_metric "$ST1_METRIC" \
    --model_type xlm_finetune \
    --seed "$SEED"

  # 4. Probability Blending: max-pooling i noisy-OR
  for AGG in max noisy_or; do
    python3 evaluate_prob_blending.py \
      --det_models_dir "$DET_DIR" \
      --cls_models_dir "$CLS_RUN/models" \
      --output_dir "../results/st1_prob_blending_xlm_finetune/seed_${SEED}" \
      --select_metric "$ST1_METRIC" \
      --model_type xlm_finetune \
      --agg_method "$AGG" \
      --seed "$SEED"
  done
done

# run it from scripts/ on eden

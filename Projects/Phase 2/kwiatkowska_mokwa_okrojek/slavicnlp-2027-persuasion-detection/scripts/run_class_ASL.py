"""
ST2 -- XLM-R fine-tuning V2 with Asymmetric Loss (ASL).

All settings are identical to run_class_v2.py (same seeds, LR, epochs, macro-AP selection,
per-label thresholds, masks, valid BG/PL/RU for Joint). Only the loss function changes:
  ASL(gamma_pos=0, gamma_neg=4, clip=0.05) instead of BCE.

  python3 run_class_ASL.py
  python3 run_class_ASL.py --seeds 42 43 44
  python3 run_class_ASL.py --asl_gamma_neg 2 --asl_clip 0.0 --output_dir ../results/classification_xlm_finetune_v2_asl_g2
"""
from run_class_v2 import main

if __name__ == "__main__":
    main(default_loss="asl", default_output_dir="../results/classification_xlm_finetune_v2_asl")

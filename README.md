# WEAR-HQNN
Implementing and evaluating quantum-inspired circuits in WEAR dataset

The `quantum-sel` model uses the same architecture as `quantum`, with a
Strongly Entangling Layer (SEL) in place of its Basic Entangler Layer. Select it
with `python main.py --model quantum-sel`; this model is available in dummy,
fit, and LOGO modes.

LOGO runs save a timestamped CSV in the project-root `output/` directory. The
CSV contains final-epoch accuracy and mAP for each held-out subject, followed
by the across-subject mean and standard deviation.

# WEAR-HQNN
Implementing and evaluating quantum-inspired circuits in WEAR dataset

The `quantum-sel` model uses the same architecture as `quantum`, with a
Strongly Entangling Layer (SEL) in place of its Basic Entangler Layer. Select it
with `python main.py --model quantum-sel`; this model is available in dummy,
fit, and LOGO modes.

LOGO runs use a default base seed of `42`; set it with `--seed` to compare
runs. In `fit` mode, the same seed controls model initialization and training
data shuffling. For example, use
`python main.py --mode fit --model classical --seed 123` and
`python main.py --mode fit --model quantum --seed 123`.
In LOGO mode, each fold uses `seed + fold index` (starting at index 0), and
training data shuffling is seeded independently so corresponding folds use
the same shuffle order across model choices. For example, run
`python main.py --mode logo --model classical --seed 123` and
`python main.py --mode logo --model quantum --seed 123`. Results are saved as
a timestamped CSV in the project-root `output/` directory, with the base seed
in the filename. The CSV contains final-epoch accuracy and mAP for each
held-out subject, followed by the across-subject mean and standard deviation.
Both `fit` and LOGO runs also save an epoch-by-epoch history CSV there with
training and validation loss, accuracy, mAP, and timing metrics.

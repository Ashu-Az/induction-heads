"""Shared hyperparameters for the induction-head demo."""

VOCAB_SIZE = 30
SEQ_LEN = 64
D_MODEL = 64
N_HEADS = 2
N_LAYERS = 2
BATCH_SIZE = 256
LR = 1e-3
EPOCHS = 30
N_TRAIN = 20_000
N_EVAL = 512
SEED = 42

CHECKPOINT = "induction_demo/checkpoint.pt"
FIGURES_DIR = "figures"

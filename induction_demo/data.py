"""Induction task data.

Two kinds of sequences:

1. `make_repeated_data` — TRAINING data, the setup from Olsson et al. (2022):
   a random prefix of VARIABLE length P is repeated cyclically to fill the
   sequence. Every token at position >= P is predictable, but only via the
   induction algorithm (attend to the position after the previous occurrence
   of the current token). The variable period is essential: with a fixed
   period, a single head can learn "always attend K positions back" — a
   purely positional shortcut that solves the task with no content matching
   (we observed exactly this: 100% repeat accuracy, chance-level performance
   on the planted-bigram probe). Varying P per sequence kills that shortcut.

2. `make_induction_data` — a harder GENERALIZATION probe: random tokens with a
   single planted pattern

       ... [A] [B] ... [A] [B] ...
           p1  p1+1    p2  p2+1

   at *random* positions. A model with a real (content-based) induction
   circuit should predict B after the second A even though it never saw this
   exact task during training.
"""

import numpy as np


def make_repeated_data(n_samples, vocab_size, seq_len, rng,
                       min_period=None, max_period=None):
    """Sequences of a random prefix repeated cyclically. Returns (seqs, periods)."""
    if min_period is None:
        min_period = seq_len // 4
    if max_period is None:
        max_period = seq_len // 2
    seqs = np.empty((n_samples, seq_len), dtype=np.int64)
    periods = rng.integers(min_period, max_period + 1, size=n_samples)
    for i, p in enumerate(periods):
        prefix = rng.integers(1, vocab_size, size=p)
        reps = -(-seq_len // p)  # ceil division
        seqs[i] = np.tile(prefix, reps)[:seq_len]
    return seqs, periods


def make_induction_data(n_samples, vocab_size, seq_len, rng):
    """Returns (seqs [n, seq_len], p1 [n], p2 [n]).

    Token 0 is reserved (never used). A is excluded from background positions
    to keep the pattern unambiguous.
    """
    seqs = np.empty((n_samples, seq_len), dtype=np.int64)
    p1s = np.empty(n_samples, dtype=np.int64)
    p2s = np.empty(n_samples, dtype=np.int64)

    half = seq_len // 2
    for i in range(n_samples):
        a = rng.integers(1, vocab_size)
        b = rng.integers(1, vocab_size)
        # Background tokens drawn from vocab minus {A}
        choices = np.setdiff1d(np.arange(1, vocab_size), [a])
        seq = rng.choice(choices, size=seq_len)

        p1 = rng.integers(0, half - 2)
        p2 = rng.integers(half, seq_len - 2)
        seq[p1], seq[p1 + 1] = a, b
        seq[p2], seq[p2 + 1] = a, b

        seqs[i] = seq
        p1s[i] = p1
        p2s[i] = p2

    return seqs, p1s, p2s

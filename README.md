# induction-heads

Training a tiny transformer from scratch and reverse-engineering the circuit that forms inside it.

Induction heads are the best-understood circuit in transformer language models: a pair of
attention heads in different layers that together implement pattern completion — if the sequence
contained `[A][B]` earlier and `A` shows up again, predict `B`. They were first described by
[Elhage et al. (2021)](https://transformer-circuits.pub/2021/framework/index.html) and linked to
in-context learning by [Olsson et al. (2022)](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html).

This repo trains a 2-layer, 2-head transformer (~230k params) on synthetic sequences where
induction is the only winning strategy, then verifies the circuit actually exists — not just that
the model gets the right answers, but that the specific two-head mechanism is implemented in the
weights.

## The task

Each training sequence is a random token prefix of length P, repeated cyclically. Every token
after position P is predictable, but only by looking back at the context.

One detail turned out to matter a lot: **P has to vary between sequences.** My first version used
a fixed period of 32, and the model hit 100% accuracy on the repeats — while a probe task showed
it had learned no induction at all. It had found a cheaper trick: a single head attending a fixed
31 positions back, driven purely by positional embeddings. Behavioral accuracy looked perfect;
the mechanism was a shortcut. Randomizing P kills that strategy and forces content-based
matching. Good reminder that accuracy tells you a task is solved, not *how*.

## What forms

Training shows the characteristic "induction bump": loss sits at chance (ln 29 ≈ 3.37) for about
200 steps, then the circuit snaps into place and all the induction metrics jump together.

![training curves](figures/training_curves.png)

After training, the analysis script checks each part of the circuit separately:

- **Previous-token head.** One layer-0 head puts 0.92 of its attention on the sub-diagonal
  (position i → i−1), writing each token's identity into its successor's residual stream.

- **Induction head.** On a held-out probe — a single `[A][B] ... [A]` planted at random
  positions in otherwise random text, never seen in training — a layer-1 head attends straight
  to the token after the earlier `A`, and the model predicts `B` with 67% probability
  (chance is 3.4%).

![attention patterns](figures/attention_patterns.png)

- **The OV circuit is a copy machine.** Multiplying out `W_U · W_O · W_V · W_E` for the
  induction head gives a vocab×vocab matrix saying how attending to token j changes the logit of
  token i. It comes out strongly diagonal (diagonal mean 16.7 vs −0.6 off-diagonal): the head is
  structurally wired to promote whatever token it attends to, independent of any particular
  input.

![ov circuit](figures/ov_circuit.png)

- **Ablation.** Zeroing the previous-token head's output path collapses the probe from
  P(B) = 0.67 to 0.06, even though the induction head itself is untouched. Neither head works
  alone; the circuit is genuinely the composition.

## Running it

Needs Python 3.10+ with torch, numpy and matplotlib (`pip install -r requirements.txt`).

```bash
python -m induction_demo.train     # ~3 min on CPU; writes checkpoint + training curves
python -m induction_demo.analyze   # head identification, OV matrix, ablation, figures
```

Seeds are fixed, so the numbers above should reproduce exactly.

## Layout

```
induction_demo/
  config.py     hyperparameters
  data.py       repeated-sequence generator + planted-bigram probe
  model.py      minimal transformer (attention weights exposed for inspection)
  train.py      training loop, logs induction metrics every 25 steps
  analyze.py    attention analysis, OV projection, ablation experiment
figures/        generated plots
```

## References

- Elhage et al., *A Mathematical Framework for Transformer Circuits*, Anthropic 2021
- Olsson et al., *In-context Learning and Induction Heads*, Anthropic 2022
- Brenndoerfer, *[Mechanistic Interpretability: Circuits, Induction Heads](https://mbrenndoerfer.com/writing/mechanistic-interpretability)* — the writeup that got me started on this

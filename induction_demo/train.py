"""Train the 2-layer transformer on repeated random sequences (Olsson et al. setup).

Each training sequence is a random prefix of VARIABLE length P repeated
cyclically, so every token at position >= P is predictable — but only via the
induction algorithm. (A fixed P admits a positional "attend K back" shortcut;
see data.py.)

Tracks, every eval interval:
  - overall next-token loss
  - accuracy on repeat tokens (positions >= P)
  - induction attention score: attention from position t back to position
    t-P+1 (the token AFTER the previous occurrence of the current token),
    averaged over repeat positions, max over layer-1 heads
  - P(B) on the held-out planted-bigram probe (generalization test)

The induction score and repeat accuracy jumping together from ~0 is the
"induction bump" — the circuit forming as a unit.
"""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from . import config as C
from .data import make_induction_data, make_repeated_data
from .model import MiniTransformer


def repeat_metrics(model, X, y, periods):
    """(repeat-position accuracy, induction attention score), per-sequence periods."""
    B, T = X.shape
    with torch.no_grad():
        logits, attn_all = model(X, return_attn=True)
        preds = logits.argmax(-1)
        pos = torch.arange(T).unsqueeze(0)  # [1, T]
        mask = pos >= periods.unsqueeze(1)  # [B, T] — predictable positions
        acc = (preds[mask] == y[mask]).float().mean().item()

        last = attn_all[-1]  # [B, H, T, T]
        ind_vals = []
        for i in range(B):
            p = int(periods[i])
            rows = torch.arange(p, T - 1)
            ind_vals.append(last[i, :, rows, rows - p + 1].mean(dim=1))  # [H]
        ind = torch.stack(ind_vals).mean(dim=0)  # [H]
    return acc, ind.max().item()


def bigram_prob(model, X, y, p2s):
    """Mean P(B) at the induction position of the planted-bigram probe."""
    with torch.no_grad():
        probs = torch.softmax(model(X), dim=-1)
        idx = torch.arange(len(X))
        return probs[idx, p2s, y[idx, p2s]].mean().item()


def main():
    torch.manual_seed(C.SEED)
    rng = np.random.default_rng(C.SEED)

    seqs, _ = make_repeated_data(C.N_TRAIN, C.VOCAB_SIZE, C.SEQ_LEN, rng)
    X, y = torch.tensor(seqs[:, :-1]), torch.tensor(seqs[:, 1:])
    loader = DataLoader(TensorDataset(X, y), batch_size=C.BATCH_SIZE, shuffle=True)

    rep, rep_p = make_repeated_data(C.N_EVAL, C.VOCAB_SIZE, C.SEQ_LEN, rng)
    rep_X, rep_y = torch.tensor(rep[:, :-1]), torch.tensor(rep[:, 1:])
    rep_p = torch.tensor(rep_p)
    big, _, big_p2 = make_induction_data(C.N_EVAL, C.VOCAB_SIZE, C.SEQ_LEN, rng)
    big_X, big_y = torch.tensor(big[:, :-1]), torch.tensor(big[:, 1:])
    big_p2 = torch.tensor(big_p2)

    model = MiniTransformer(C.VOCAB_SIZE, C.D_MODEL, C.N_HEADS, C.N_LAYERS, C.SEQ_LEN - 1)
    opt = torch.optim.AdamW(model.parameters(), lr=C.LR)
    loss_fn = nn.CrossEntropyLoss()

    history = {"step": [], "loss": [], "acc": [], "ind_score": [], "b_prob": []}
    step, eval_every = 0, 25

    for epoch in range(C.EPOCHS):
        for xb, yb in loader:
            logits = model(xb)
            loss = loss_fn(logits.reshape(-1, C.VOCAB_SIZE), yb.reshape(-1))
            opt.zero_grad()
            loss.backward()
            opt.step()

            if step % eval_every == 0:
                model.eval()
                acc, ind = repeat_metrics(model, rep_X, rep_y, rep_p)
                bp = bigram_prob(model, big_X, big_y, big_p2)
                model.train()
                history["step"].append(step)
                history["loss"].append(loss.item())
                history["acc"].append(acc)
                history["ind_score"].append(ind)
                history["b_prob"].append(bp)
            step += 1
        print(
            f"epoch {epoch + 1:2d}/{C.EPOCHS}  loss={loss.item():.4f}  "
            f"repeat acc={history['acc'][-1]:.3f}  "
            f"induction attn={history['ind_score'][-1]:.3f}  "
            f"P(B) probe={history['b_prob'][-1]:.3f}"
        )

    torch.save(model.state_dict(), C.CHECKPOINT)
    print(f"saved checkpoint -> {C.CHECKPOINT}")

    os.makedirs(C.FIGURES_DIR, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(history["step"], history["loss"])
    axes[0].set(xlabel="step", ylabel="training loss", title="Loss")
    axes[1].plot(history["step"], history["acc"], label="repeat-position accuracy")
    axes[1].plot(history["step"], history["ind_score"], label="induction attention score")
    axes[1].plot(history["step"], history["b_prob"], label="P(B) on planted-bigram probe")
    axes[1].set(xlabel="step", title="The induction bump")
    axes[1].legend()
    fig.tight_layout()
    out = os.path.join(C.FIGURES_DIR, "training_curves.png")
    fig.savefig(out, dpi=150)
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()

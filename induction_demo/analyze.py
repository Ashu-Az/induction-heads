"""Mechanistic analysis of the trained model.

Three pieces of evidence that the induction circuit exists:
  1. Attention heatmaps on a probe sequence (layer-1 head lights up at (p2, p1+1)).
  2. Previous-token head: one layer-0 head concentrates attention on the sub-diagonal.
  3. OV copy circuit: W_U @ W_O @ W_V @ W_E for the induction head is ~diagonal.

Run `python -m induction_demo.train` first.
"""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from . import config as C
from .data import make_induction_data
from .model import MiniTransformer


def load_model():
    model = MiniTransformer(C.VOCAB_SIZE, C.D_MODEL, C.N_HEADS, C.N_LAYERS, C.SEQ_LEN - 1)
    model.load_state_dict(torch.load(C.CHECKPOINT))
    model.eval()
    return model


def prev_token_scores(attn_layer0):
    """Mean sub-diagonal attention weight per head. attn_layer0: [B, H, T, T]."""
    sub = attn_layer0.diagonal(offset=-1, dim1=-2, dim2=-1)  # [B, H, T-1]
    return sub.mean(dim=(0, 2))  # [H]


def induction_scores(attn_last, p1s, p2s):
    """Mean attention from p2 back to p1+1, per head."""
    idx = torch.arange(attn_last.shape[0])
    return attn_last[idx, :, p2s, :][idx, :, p1s + 1].mean(dim=0)  # [H]


def ov_effect_matrix(model, layer, head):
    """Full OV circuit through embed/unembed: [vocab, vocab].

    entry (i, j) = how much attending to token j promotes logit for token i.
    (LayerNorms are ignored — a standard simplification at this scale.)
    """
    attn = model.blocks[layer].attn
    d_k = C.D_MODEL // C.N_HEADS
    W_V = attn.W_V.weight.T.view(C.D_MODEL, C.N_HEADS, d_k)[:, head, :]  # [d_model, d_k]
    W_O = attn.W_O.weight[:, head * d_k : (head + 1) * d_k]  # [d_model, d_k]
    OV = W_O @ W_V.T  # [d_model, d_model]
    W_E = model.embed.weight  # [vocab, d_model]
    W_U = model.unembed.weight  # [vocab, d_model]
    return (W_U @ OV @ W_E.T).detach()


def main():
    model = load_model()
    rng = np.random.default_rng(C.SEED + 1)
    seqs, p1s, p2s = make_induction_data(C.N_EVAL, C.VOCAB_SIZE, C.SEQ_LEN, rng)
    X = torch.tensor(seqs[:, :-1])
    p1s_t = torch.tensor(p1s)
    p2s_t = torch.tensor(p2s)

    with torch.no_grad():
        logits, attn_all = model(X, return_attn=True)

    # -- 1. Head roles ------------------------------------------------------
    prev = prev_token_scores(attn_all[0])
    ind = induction_scores(attn_all[-1], p1s_t, p2s_t)
    prev_head = int(prev.argmax())
    ind_head = int(ind.argmax())

    print("Layer 0 mean previous-token attention per head:", [f"{v:.3f}" for v in prev])
    print(f"  -> previous-token head: L0H{prev_head}")
    print("Layer 1 mean induction attention per head:     ", [f"{v:.3f}" for v in ind])
    print(f"  -> induction head:      L1H{ind_head}")

    probs = torch.softmax(logits, dim=-1)
    idx = torch.arange(len(X))
    b_tokens = torch.tensor(seqs[np.arange(len(seqs)), p2s + 1])  # B = token after second A
    b_prob = probs[idx, p2s_t, b_tokens].mean().item()
    top1_acc = (logits[idx, p2s_t].argmax(-1) == b_tokens).float().mean().item()
    print(f"P(B at induction position) = {b_prob:.3f}   top-1 accuracy = {top1_acc:.3f}")
    print(f"(chance = {1 / (C.VOCAB_SIZE - 1):.3f})")

    # -- 2. Attention heatmaps on one probe sequence ------------------------
    os.makedirs(C.FIGURES_DIR, exist_ok=True)
    s = 0
    fig, axes = plt.subplots(2, C.N_HEADS, figsize=(9, 8))
    for layer in range(2):
        for head in range(C.N_HEADS):
            ax = axes[layer, head]
            ax.imshow(attn_all[layer][s, head].numpy(), cmap="viridis")
            ax.set_title(f"L{layer}H{head}")
            ax.set_xlabel("key position")
            ax.set_ylabel("query position")
    # Mark the induction cell (p2, p1+1) on the induction head's panel
    axes[1, ind_head].scatter([p1s[s] + 1], [p2s[s]], marker="s", s=80,
                              facecolors="none", edgecolors="red")
    fig.suptitle(
        f"Attention patterns (probe seq: A@{p1s[s]}, B@{p1s[s] + 1}, A again@{p2s[s]};"
        f" red box = induction cell)"
    )
    fig.tight_layout()
    out = os.path.join(C.FIGURES_DIR, "attention_patterns.png")
    fig.savefig(out, dpi=150)
    print(f"saved -> {out}")

    # -- 3. OV copy circuit -------------------------------------------------
    ov = ov_effect_matrix(model, layer=1, head=ind_head)[1:, 1:]  # drop unused token 0
    diag = float(ov.diagonal().mean())
    off = float((ov.sum() - ov.diagonal().sum()) / (ov.numel() - len(ov)))
    print(f"OV effect: diagonal mean = {diag:.3f}, off-diagonal mean = {off:.3f}, "
          f"copy ratio = {diag / (abs(off) + 1e-8):.1f}")

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(ov.numpy(), cmap="RdBu_r",
                   vmin=-abs(ov).max(), vmax=abs(ov).max())
    ax.set(xlabel="attended token j", ylabel="promoted logit i",
           title=f"Full OV circuit of induction head L1H{ind_head}\n"
                 f"(diagonal = copy behavior)")
    fig.colorbar(im)
    fig.tight_layout()
    out = os.path.join(C.FIGURES_DIR, "ov_circuit.png")
    fig.savefig(out, dpi=150)
    print(f"saved -> {out}")

    # -- 4. Ablation: knock out the previous-token head ---------------------
    # Zero L0's prev-token head output by zeroing its W_O columns; if the
    # two-head circuit story is right, induction behavior should collapse.
    d_k = C.D_MODEL // C.N_HEADS
    with torch.no_grad():
        W_O = model.blocks[0].attn.W_O.weight
        saved = W_O[:, prev_head * d_k : (prev_head + 1) * d_k].clone()
        W_O[:, prev_head * d_k : (prev_head + 1) * d_k] = 0
        logits_abl = model(X)
        probs_abl = torch.softmax(logits_abl, dim=-1)
        b_prob_abl = probs_abl[idx, p2s_t, b_tokens].mean().item()
        W_O[:, prev_head * d_k : (prev_head + 1) * d_k] = saved
    print(f"Ablating previous-token head L0H{prev_head}: "
          f"P(B) {b_prob:.3f} -> {b_prob_abl:.3f}")


if __name__ == "__main__":
    main()

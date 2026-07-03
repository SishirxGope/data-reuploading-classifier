"""
experiment.py — main experiment for Project 03 (Data Re-Uploading Classifier)
=============================================================================

Figures:
  fig1_circuit_diagram.png     — the single-qubit re-uploading circuit
  fig2_depth_sweep.png         — accuracy vs #layers: re-upload vs no-re-upload
                                 vs 2-qubit (depth-for-width), averaged over seeds
  fig3_decision_boundaries.png — single-qubit boundary growing with depth
  fig4_bloch_sphere.png        — learned class separation on the Bloch sphere

Run:  python experiment.py
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import pennylane as qml
from pennylane import numpy as pnp

from sklearn.datasets import make_circles
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

from model import (make_circuit, init_params, train, accuracy,
                   predict_raw, n_parameters)

plt.rcParams.update({"figure.facecolor": "white", "axes.facecolor": "white"})
HERE = os.path.dirname(os.path.abspath(__file__))
SEED = 42
np.random.seed(SEED)

# Data: concentric circles — impossible for a line, a hard test for one qubit.
X, y01 = make_circles(n_samples=200, noise=0.10, factor=0.4, random_state=SEED)
X = MinMaxScaler(feature_range=(-np.pi, np.pi)).fit_transform(X)
y = 2 * y01 - 1

X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3,
                                          random_state=SEED, stratify=y)

LAYERS = [1, 2, 3, 4, 5, 6]
SEEDS = [0, 1, 2]           # average over inits for smooth curves
EPOCHS = 80
CONFIGS = {
    "1 qubit + re-upload":   dict(n_qubits=1, reupload=True,  color="#d62728"),
    "1 qubit, NO re-upload": dict(n_qubits=1, reupload=False, color="#7f7f7f"),
    "2 qubits + re-upload":  dict(n_qubits=2, reupload=True,  color="#1f77b4"),
}


def train_one(n_qubits, n_layers, reupload, seed):
    circuit, bloch = make_circuit(n_qubits, n_layers, reupload)
    params = init_params(n_qubits, n_layers, seed=seed)
    bias = pnp.array(0.0, requires_grad=True)
    params, bias = train(circuit, params, bias, X_tr, y_tr, epochs=EPOCHS, lr=0.1)
    acc = accuracy(circuit, params, bias, X_te, y_te)
    return acc, (circuit, bloch, params, bias)


def main():
    sweep_mean = {name: [] for name in CONFIGS}
    sweep_std = {name: [] for name in CONFIGS}
    saved_1q = {}  # best 1-qubit re-upload model at each depth (for viz)

    for name, cfg in CONFIGS.items():
        print(f"\n=== {name} ===")
        for L in LAYERS:
            accs, best = [], (-1, None)
            for s in SEEDS:
                acc, model = train_one(cfg["n_qubits"], L, cfg["reupload"], s)
                accs.append(acc)
                if acc > best[0]:
                    best = (acc, model)
            sweep_mean[name].append(float(np.mean(accs)))
            sweep_std[name].append(float(np.std(accs)))
            print(f"  L={L}  test_acc={np.mean(accs):.3f} +/- {np.std(accs):.3f}  "
                  f"(params={n_parameters(cfg['n_qubits'], L)})")
            if name == "1 qubit + re-upload":
                saved_1q[L] = best[1]

    lin = accuracy_score(y_te, SVC(kernel="linear").fit(X_tr, y_tr).predict(X_te))
    print(f"\nClassical linear SVM baseline: {lin:.3f}")

    # ---- Figure 1: circuit diagram ----
    c2, _ = make_circuit(1, 2, True)
    p2 = init_params(1, 2, seed=0)
    fig1, _ = qml.draw_mpl(c2, decimals=2, style="pennylane")(p2, pnp.array([[0.9, -0.6]]))
    fig1.suptitle("Figure 1 — Single-qubit re-uploading circuit (2 layers)\n"
                  "Rot(w*x + theta): affine data re-upload + trainable angles")
    fig1.savefig(os.path.join(HERE, "fig1_circuit_diagram.png"), dpi=120, bbox_inches="tight")

    # ---- Figure 2: accuracy vs depth (headline) ----
    fig2, ax = plt.subplots(figsize=(9, 6))
    for name, cfg in CONFIGS.items():
        m = np.array(sweep_mean[name]); sd = np.array(sweep_std[name])
        ax.plot(LAYERS, m, "o-", color=cfg["color"], label=name, linewidth=2)
        ax.fill_between(LAYERS, m - sd, m + sd, color=cfg["color"], alpha=0.15)
    ax.axhline(lin, color="black", ls=":", label=f"classical linear SVM ({lin:.2f})")
    ax.axhline(0.5, color="gray", ls="--", alpha=0.5, label="random chance")
    ax.set_xlabel("number of re-uploading layers (depth)")
    ax.set_ylabel("test accuracy")
    ax.set_title("Figure 2 — Depth substitutes for width\n"
                 "single qubit needs re-uploading; a 2nd qubit reaches accuracy with less depth")
    ax.set_ylim(0.4, 1.02); ax.legend(); ax.grid(alpha=0.3)
    fig2.tight_layout()
    fig2.savefig(os.path.join(HERE, "fig2_depth_sweep.png"), dpi=120)

    # ---- Figure 3: boundary vs depth ----
    GRID = 60
    xx, yy = np.meshgrid(np.linspace(-np.pi, np.pi, GRID), np.linspace(-np.pi, np.pi, GRID))
    grid = pnp.array(np.c_[xx.ravel(), yy.ravel()])
    show_L = [1, 2, 4, 6]
    fig3, axes = plt.subplots(1, len(show_L), figsize=(5 * len(show_L), 5))
    for ax, L in zip(axes, show_L):
        circuit, _, params, bias = saved_1q[L]
        Z = np.array(pnp.sign(predict_raw(circuit, params, bias, grid))).reshape(xx.shape)
        ax.contourf(xx, yy, Z, alpha=0.3, cmap="coolwarm")
        ax.scatter(X_te[:, 0], X_te[:, 1], c=y_te, cmap="coolwarm", edgecolors="k", s=30)
        acc = accuracy(circuit, params, bias, X_te, y_te)
        ax.set_title(f"1 qubit, {L} layer(s)\ntest acc {acc:.2f}")
        ax.set_xlabel("x1"); ax.set_ylabel("x2")
    fig3.suptitle("Figure 3 — A single qubit's boundary grows more complex with depth")
    fig3.tight_layout()
    fig3.savefig(os.path.join(HERE, "fig3_decision_boundaries.png"), dpi=120)

    # ---- Figure 4: Bloch sphere of best single-qubit model ----
    bestL = max(saved_1q, key=lambda L: sweep_mean["1 qubit + re-upload"][L - 1])
    circuit, bloch, params, bias = saved_1q[bestL]
    Xb = pnp.array(np.asarray(X_te), requires_grad=False)
    vecs = np.array(bloch(params, Xb), dtype=float).T  # (N, 3)
    acc = accuracy(circuit, params, bias, X_te, y_te)

    fig4 = plt.figure(figsize=(8, 7))
    ax = fig4.add_subplot(111, projection="3d")
    u, v = np.mgrid[0:2 * np.pi:24j, 0:np.pi:12j]
    ax.plot_wireframe(np.cos(u) * np.sin(v), np.sin(u) * np.sin(v), np.cos(v),
                      color="lightgray", alpha=0.4, linewidth=0.5)
    m0 = y_te == -1
    ax.scatter(vecs[m0, 0], vecs[m0, 1], vecs[m0, 2], c="#3b6fb0", s=35, label="class -1")
    ax.scatter(vecs[~m0, 0], vecs[~m0, 1], vecs[~m0, 2], c="#c0392b", s=35, label="class +1")
    ax.set_title(f"Figure 4 — Learned Bloch-sphere separation\n"
                 f"single qubit, {bestL} layers, test acc {acc:.2f}")
    ax.set_xlabel("<X>"); ax.set_ylabel("<Y>"); ax.set_zlabel("<Z>"); ax.legend()
    fig4.tight_layout()
    fig4.savefig(os.path.join(HERE, "fig4_bloch_sphere.png"), dpi=120)

    # ---- persist for README ----
    with open(os.path.join(HERE, "results_summary.txt"), "w") as f:
        f.write(f"LAYERS={LAYERS}\n")
        for name in CONFIGS:
            f.write(f"{name}_mean={[round(a,3) for a in sweep_mean[name]]}\n")
        f.write(f"linear_svm={lin:.3f}\nbest_1qubit_layers={bestL}\nbest_1qubit_acc={acc:.3f}\n")

    print(f"\nSaved 4 figures + results_summary.txt to {HERE}")
    print("\n================ SUMMARY (mean test acc over seeds) ================")
    for name in CONFIGS:
        print(f"{name:24s} {[round(a,2) for a in sweep_mean[name]]}")
    print(f"{'linear SVM':24s} {lin:.2f}")
    print(f"best single qubit: {bestL} layers -> {acc:.3f}")


if __name__ == "__main__":
    main()

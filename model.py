"""
model.py — Data Re-Uploading Classifier
========================================

Core idea (Perez-Salinas et al., 2020): a single qubit becomes a *universal*
classifier if you interleave data-encoding with trainable rotations repeatedly,
instead of loading the data only once at the start.

Each processing layer applies ONE single-qubit rotation whose angles are an
affine function of the input — trainable weights w times the features, plus a
trainable bias theta (the paper's construction):

        Rot( w0*x0 + theta0 ,  w1*x1 + theta1 ,  theta2 )

Why re-uploading matters: on a single qubit, consecutive rotations *compose*
into one net rotation. Load the data once and adding depth is useless — the
circuit collapses to a single rotation (a linear boundary). Re-uploading breaks
that collapse: each fresh data injection sits between trainable rotations, so
depth genuinely adds nonlinearity. Circuit DEPTH substitutes for qubit WIDTH.

Performance note: the circuit is written for PennyLane *parameter broadcasting*
— an entire batch X of shape (N, 2) is evaluated in a single QNode call (the
rotation angles become length-N vectors). This is ~100x faster than looping one
point at a time.
"""

import numpy as np
import pennylane as qml
from pennylane import numpy as pnp


def make_circuit(n_qubits=1, n_layers=3, reupload=True, diff_method="backprop"):
    """Return (circuit, bloch) QNodes that act on a whole batch X of shape (N,2).

    circuit(params, X) -> <Z_0> per row, shape (N,)
    bloch(params, X)   -> [<X_0>,<Y_0>,<Z_0>], each shape (N,)
    """
    wires = list(range(n_qubits))
    dev = qml.device("default.qubit", wires=n_qubits)

    def build(params, X):
        x0, x1 = X[:, 0], X[:, 1]
        ones = pnp.ones(X.shape[0])
        for l in range(n_layers):
            for q in wires:
                w = params[l, q, 0]
                th = params[l, q, 1]
                if reupload or l == 0:
                    a0 = w[0] * x0 + th[0] * ones      # affine data re-upload
                    a1 = w[1] * x1 + th[1] * ones
                    a2 = th[2] * ones
                else:
                    a0 = th[0] * ones                  # no data — pure rotation
                    a1 = th[1] * ones
                    a2 = th[2] * ones
                qml.Rot(a0, a1, a2, wires=q)
            if n_qubits > 1:
                for q in wires:
                    qml.CNOT(wires=[wires[q], wires[(q + 1) % n_qubits]])

    @qml.qnode(dev, diff_method=diff_method)
    def circuit(params, X):
        build(params, X)
        return qml.expval(qml.PauliZ(0))

    @qml.qnode(dev, diff_method=diff_method)
    def bloch(params, X):
        build(params, X)
        return [qml.expval(qml.PauliX(0)),
                qml.expval(qml.PauliY(0)),
                qml.expval(qml.PauliZ(0))]

    return circuit, bloch


def init_params(n_qubits, n_layers, seed=0):
    """Weights ~ 1 (data enters at unit scale); angles ~ 0 (small random)."""
    rng = pnp.random.default_rng(seed)
    p = np.zeros((n_layers, n_qubits, 2, 3))
    p[:, :, 0, :] = 1.0 + 0.1 * rng.standard_normal((n_layers, n_qubits, 3))
    p[:, :, 1, :] = 0.1 * rng.standard_normal((n_layers, n_qubits, 3))
    return pnp.array(p, requires_grad=True)


def n_parameters(n_qubits, n_layers):
    return n_layers * n_qubits * 2 * 3 + 1  # +1 for the classical bias


# ---------------------------------------------------------------------------
# Loss / metrics / training  (all batched — one QNode call per evaluation)
# ---------------------------------------------------------------------------
def predict_raw(circuit, params, bias, X):
    Xb = pnp.array(np.asarray(X), requires_grad=False)
    return circuit(params, Xb) + bias


def accuracy(circuit, params, bias, X, y):
    preds = pnp.sign(predict_raw(circuit, params, bias, X))
    return float(np.mean(np.asarray(preds) == np.asarray(y)))


def train(circuit, params, bias, X_tr, y_tr, epochs=80, lr=0.1):
    """Full-batch Adam; the whole training set is one broadcasted circuit call."""
    opt = qml.AdamOptimizer(stepsize=lr)
    Xb = pnp.array(np.asarray(X_tr), requires_grad=False)
    yb = pnp.array(np.asarray(y_tr), requires_grad=False)

    def cost(p, b):
        preds = circuit(p, Xb) + b
        return pnp.mean((preds - yb) ** 2)

    for _ in range(epochs):
        params, bias = opt.step(cost, params, bias)
    return params, bias

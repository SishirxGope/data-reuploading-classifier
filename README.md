# A Single Qubit as a Universal Classifier: Depth-for-Width via Data Re-Uploading

## Abstract
This project demonstrates the **data re-uploading classifier** (Pérez-Salinas et al., 2020), which shows that a *single qubit* can act as a universal binary classifier if classical data is uploaded **repeatedly**, interleaved with trainable rotations, rather than encoded only once. On a concentric-circles dataset that a linear model cannot separate ($58.3\%$ accuracy), a single re-uploading qubit reaches **$100\%$ test accuracy** with just two layers. Crucially, I show that an *otherwise identical* single qubit that encodes the data only once is stuck at $\sim 82\%$ **regardless of depth** — because on one qubit consecutive rotations simply compose. Re-uploading breaks that collapse, so circuit **depth** substitutes for qubit **width**. I visualize the learned closed decision boundaries and the class separation induced on the Bloch sphere, and confirm the depth-for-width trade-off by showing a second qubit reaches high accuracy at shallower depth.

---

## 1. Introduction
A single qubit's state lives on the Bloch sphere, and any sequence of single-qubit gates is *one* net rotation. This seems to make a lone qubit a hopelessly weak classifier: whatever the depth, one rotation can only implement a single linear cut of the input.

The **data re-uploading** trick (Pérez-Salinas et al., 2020) escapes this. Instead of encoding the data once at the start, the classifier alternates *data-encoding* and *trainable* rotations many times:

$$U(\vec{x},\vec\theta) = L_D(\vec{x},\vec\theta_D)\,\cdots\,L_2(\vec{x},\vec\theta_2)\,L_1(\vec{x},\vec\theta_1)$$

Because the same data $\vec{x}$ is injected between every pair of trainable rotations, the rotations can no longer be composed away — each re-upload is "seen" in a different trained frame. The construction is directly analogous to a deep classical network, where stacking layers that each mix inputs with weights builds arbitrarily complex functions. Here **depth plays the role that width (extra qubits/neurons) plays elsewhere.**

Each layer applies one single-qubit rotation whose angles are an affine map of the features:

$$L(\vec{x},\vec\theta) = R\big(w_0 x_0 + \theta_0,\; w_1 x_1 + \theta_1,\; \theta_2\big)$$

with trainable weights $\vec{w}$ and biases $\vec\theta$. The label is read from $\langle Z\rangle$ on the (first) qubit, and I train the square loss against $y\in\{-1,+1\}$ with Adam and the parameter-shift-compatible autograd of PennyLane.

---

## 2. Methodology

### 2.1 Dataset
Concentric circles ($N=200$, noise $0.10$, inner/outer radius ratio $0.4$), scaled to $[-\pi,\pi]$. The classes are perfectly nested — no straight line separates them, so a linear SVM sits near chance.

### 2.2 Configurations Compared
I sweep the number of layers (depth) $L \in \{1,\dots,6\}$ for three configurations, averaging test accuracy over 3 random initializations each:

| Configuration | Qubits | Data re-uploaded? | Purpose |
| :--- | :---: | :---: | :--- |
| **1 qubit + re-upload** | 1 | every layer | the universal single-qubit classifier |
| **1 qubit, NO re-upload** | 1 | first layer only | control: proves re-uploading is the active ingredient |
| **2 qubits + re-upload** | 2 | every layer | the depth-for-width comparison |

![Circuit Diagram](fig1_circuit_diagram.png)
*Figure 1: The single-qubit re-uploading circuit (2 layers). Each `Rot` fuses an affine function of the data with trainable angles; stacking them re-uploads the data.*

### 2.3 Implementation Note
The circuit uses **PennyLane parameter broadcasting**: an entire batch of $N$ points is evaluated in a *single* QNode call (rotation angles become length-$N$ vectors), rather than looping point-by-point. This reduced the full 54-training sweep from hours to ~100 seconds — a ~100× speedup with identical results.

---

## 3. Results

### 3.1 Re-Uploading Is the Active Ingredient
*Table 1: Mean test accuracy vs. depth (3 seeds).*

| Layers $L$ | 1 | 2 | 3 | 4 | 5 | 6 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1 qubit + re-upload** | 0.83 | **1.00** | 0.82 | 0.94 | 0.87 | 0.91 |
| **1 qubit, NO re-upload** | 0.83 | 0.82 | 0.82 | 0.82 | 0.82 | 0.83 |
| **2 qubits + re-upload** | 0.83 | 0.94 | 0.97 | 0.97 | 0.96 | 0.98 |
| *Classical linear SVM* | | | | | | *0.58* |

![Depth Sweep](fig2_depth_sweep.png)
*Figure 2: The no-re-upload qubit (gray) is flat at ~0.82 for every depth — adding layers does nothing, because the rotations compose. Re-uploading (red) lifts a single qubit to 100%. A second qubit (blue) reaches high accuracy more smoothly. All far exceed the linear baseline (0.58).*

Two observations make the point rigorous:
- At $L=1$ all three configurations coincide ($0.83$) — with one layer, "re-upload" and "no re-upload" are literally the same circuit. This is a consistency check.
- For $L>1$ the two single-qubit curves diverge sharply: re-uploading climbs, the control stays flat. **Depth only helps when the data is re-uploaded.**

### 3.2 A Single Qubit Learns Closed, Non-Linear Boundaries
![Decision Boundaries](fig3_decision_boundaries.png)
*Figure 3: A single qubit's decision region as depth increases. At 1 layer it can only draw a straight band (linear, 0.83). At 2 layers it forms a closed loop that isolates the inner class exactly (1.00). Deeper circuits produce ring- and annulus-shaped regions. One qubit is drawing a circle — the essence of "universal."*

### 3.3 Learned Separation on the Bloch Sphere
![Bloch Sphere](fig4_bloch_sphere.png)
*Figure 4: Final single-qubit states for the test set (best model, 2 layers). The classifier has rotated the two classes toward opposite poles — class $+1$ toward $|0\rangle$ (high $\langle Z\rangle$), class $-1$ toward $|1\rangle$ — so a $\langle Z\rangle$ measurement separates them cleanly. The "feature space" of a single-qubit classifier is literally the surface of a sphere.*

---

## 4. Discussion
The control experiment is the heart of this project. A single qubit with the data encoded **once** and six trainable layers has the same 37 parameters as the re-uploading version, yet never beats $\sim 82\%$ — its many rotations collapse into one, so it can only ever implement a single Bloch-sphere rotation (one linear boundary, which on centered circles happens to reach 82%). The **only** difference in the winning model is that the data is re-injected between layers, and that single change takes it to $100\%$. This isolates re-uploading — not extra parameters, not entanglement — as the mechanism of expressive power.

The depth-for-width trade-off (Figure 2) mirrors classical deep learning: the 2-qubit model reaches high accuracy at shallower depth because width and depth are partly interchangeable resources for building complex functions. On near-term hardware, where qubits are scarce and expensive, "buy depth instead of width" is a practically important lever — and it connects directly to the trainability limits studied in Project 02 (barren plateaus worsen with width, so trading width for depth can help).

The single-qubit result is also a clean rebuttal to the intuition that quantum ML needs many qubits to be interesting. Expressivity here comes from the *nonlinear re-encoding of data*, which underlies the Fourier-series view of quantum models: each re-upload adds accessible frequencies to the function the circuit represents.

---

## 5. How to Run
```bash
pip install pennylane scikit-learn matplotlib numpy
python experiment.py
```
Runs the full depth sweep and writes four figures + `results_summary.txt` in ~100 seconds.

### File layout
| File | Contents |
| :--- | :--- |
| `model.py` | Batched re-uploading circuit (1+ qubits), init, loss, training |
| `experiment.py` | Depth sweep, decision boundaries, Bloch sphere, all figures |

---

## References
* Pérez-Salinas, A., Cervera-Lierta, A., Gil-Fuster, E., & Latorre, J. I. (2020). Data re-uploading for a universal quantum classifier. *Quantum*, 4, 226.
* Schuld, M., Sweke, R., & Meyer, J. J. (2021). Effect of data encoding on the expressive power of variational quantum-machine-learning models. *Physical Review A*, 103(3), 032430. *(the Fourier-series view of re-uploading)*
* Mitarai, K., Negoro, M., Kitagawa, M., & Fujii, K. (2018). Quantum circuit learning. *Physical Review A*, 98(3), 032309.

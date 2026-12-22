# Induction Surgery: Causal Mediation Analysis of Induction Heads in Pure Vanilla JavaScript

[![Live Demo](https://img.shields.io/badge/demo-GitHub%20Pages-22c55e?style=flat-square&logo=github)](https://synthrakx.github.io/induction-surgery/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg?style=flat-square)](LICENSE)
[![Zero Dependencies](https://img.shields.io/badge/Dependencies-$0.00%20CDN%20(Pure%20Vanilla%20JS)-amber?style=flat-square)](transformer_engine.js)
[![Tests](https://img.shields.io/badge/Tests-22%2F22%20Boundary%20+%20Parity%20Passed-emerald?style=flat-square)](test_engine.js)
[![Architecture](https://img.shields.io/badge/Architecture-2L--1H--PreLN--AttentionOnly-cyan?style=flat-square)](manifest.json)

> **Interactive mechanistic interpretability explorable performing direct causal mediation analysis (activation patching) on a 2-layer Pre-LN attention-only transformer in real-time inside the browser.**

---

## Abstract

We present **Induction Surgery**, a self-contained, zero-dependency browser workbench that mathematically isolates and intervenes on the circuit components responsible for induction capabilities in small autoregressive transformers.

Operating on a 2-layer, 1-head, Pre-LN attention-only model ($d_{\text{model}} = 64, d_{\text{head}} = 64, |V| = 50, T = 16$, tied embeddings $W_U = W_E$, $37{,}938$ parameters / $151{,}752$ bytes), the tool performs causal mediation analysis (Pearl, 2001; Vig et al., 2020; Meng et al., 2022) to prove that the second-layer attention head ($L_1H_0$) functions as an **induction head** via a two-stage composition:

1. **Routing vs. Cargo Separation ($L_1$):** Freezing clean attention patterns while feeding corrupted values collapses induction recovery ($lvert\text{CE}\rvert \le 0.36\%$), whereas restoring clean value representations at the carrier position restores $\text{CE}_{\text{values}@\text{carrier}} \ge 91.4\%$ of the clean logit margin.
2. **Upstream Information Transfer ($L_0 \to L_1$):** Intervening on Layer 0 head outputs ($z_0$) at the carrier position restores $77.2\%\text{--}98.1\%$ of clean induction, driven by Layer 0 value features at the corrupted prior position ($88.6\%\text{--}103.8\%$), with exactly $0.00\%$ leakage across upstream tokens.

---

## Causal Mediation Summary

$$\text{CE}(h) = \frac{\Delta(x_{\text{corrupt}} \mid \text{do}(h = h_{\text{clean}})) - \Delta(x_{\text{corrupt}})}{\Delta(x_{\text{clean}}) - \Delta(x_{\text{corrupt}})}$$

Where logit difference is defined as:

$$\Delta(x) = \text{logit}(x)_{y_{\text{clean}}} - \text{logit}(x)_{y_{\text{corrupt}}}$$

| Component Intervened | Causal Role | Measured Indirect Effect (CE) | Mechanistic Interpretation |
| :--- | :--- | :--- | :--- |
| **Pattern $A^{(1)}$ at query** | Routing ($QK \to A$) | $\lvert\text{CE}\rvert \le 0.36\%$ | Routing survives corruption |
| **Values $V^{(1)}$ at carrier** | Cargo ($V \to OV$) | $91.4\text{--}98.9\%$ | Cargo carries the prediction |
| **Head output $z_1$ at query** | $OV$ circuit end-to-end | $93.1\text{--}98.2\%$ | Consistent with values result |
| **Pattern $A^{(0)}$ at carrier** | $L_0$ routing | $\lvert\text{CE}\rvert \le 3.6\%$ | $L_0$ routing also survives |
| **Head output $z_0$ at carrier** | $L_0 \to L_1$ input composition | $77.2\text{--}98.1\%$ | Upstream representation transfer |
| **Values $V^{(0)}$ at corrupt position** | $L_0$ initial embedding cargo | $88.6\text{--}103.8\%$ | Initial token identity carrier |
| **Values $V^{(0)}$ at upstream positions** | Non-carrier $L_0$ values | $0.00\%$ | Causal isolation verified |

$\text{CE} \approx 1$ indicates full recovery of the clean model's induction margin under the intervention.

---

## Architecture & Mathematical Specification

```text
Input Tokens: x = [t_0, t_1, ..., t_{T-1}]
                      │
           Embedding Lookup (E ∈ R^{50 × 64})
                      │
                 Residual Stream x_0
                      │
┌─────────────────────┴──────────────────────┐
│ Layer 0: Attention Head (Pre-LN)           │
│   h_0 = LayerNorm(x_0)                     │
│   q_0 = h_0 W_Q^{(0)}, k_0 = h_0 W_K^{(0)} │
│   A^{(0)} = Softmax(q_0 k_0^T / 8 + M)     │
│   v_0 = h_0 W_V^{(0)}                      │
│   z_0 = A^{(0)} v_0                        │
│   x_1 = x_0 + z_0 W_O^{(0)}                │
└─────────────────────┬──────────────────────┘
                      │
                 Residual Stream x_1
                      │
┌─────────────────────┴──────────────────────┐
│ Layer 1: Induction Head (Pre-LN)           │
│   h_1 = LayerNorm(x_1)                     │
│   q_1 = h_1 W_Q^{(1)}, k_1 = h_1 W_K^{(1)} │
│   A^{(1)} = Softmax(q_1 k_1^T / 8 + M)     │
│   v_1 = h_1 W_V^{(1)}                      │
│   z_1 = A^{(1)} v_1                        │
│   x_2 = x_1 + z_1 W_O^{(1)}                │
└─────────────────────┬──────────────────────┘
                      │
                 Residual Stream x_2
                      │
                  LayerNorm
                      │
       Unembedding (W_U = E^T ∈ R^{64 × 50})
                      │
                 Logits ∈ R^{50}
```

### Parameter Count Verification

$\text{Token embedding} = 50 \times 64 = 3{,}200 \qquad \text{Positional embedding} = 16 \times 64 = 1{,}024$

$\text{Per layer} = \underbrace{128}_{\text{LN}} + \underbrace{12{,}288 + 192}_{\text{QKV } (W+b)} + \underbrace{4{,}096 + 64}_{\text{Out } (W+b)} = 16{,}768$

$\text{Total} = 4{,}224 + 2 \times 16{,}768 + 128\ \text{(final LN)} + 50\ \text{(unembedding bias)} = 37{,}938 \quad (151{,}752 \text{ bytes})$

---

## Quickstart & Local Execution

No build step, no package manager, no internet required. Cost: **$0.00**.

```bash
git clone https://github.com/synthrakx/induction-surgery.git
cd induction-surgery
```

**Option 1 — Local static server (recommended):**

Because the page fetches its binary artifacts via `fetch()`, `file://` will not work due to browser CORS policies:

```bash
python3 -m http.server 8000
# then open http://localhost:8000/
```

**Option 2 — Headless Node.js execution:**

```bash
node test_engine.js
```

---

## Validation Test Suite

Run the full headless engine verification suite:

```bash
node test_engine.js
```

The test harness guarantees:
1. **Binary Integrity:** SHA-256 hash match on `weights.bin` (`1a7b1018...`).
2. **Logit Parity:** Numerical agreement against stored PyTorch reference logits with $\text{worst } \lvert\text{diff}\rvert = 4.29 \times 10^{-6} < 10^{-4}$.
3. **Boundary Robustness:** 22/22 illegal input guards throw descriptive errors.
4. **Causal Verification:** 10 evaluation prompts validate that $L_1$ Values patching reproduces $\text{CE} \ge 91.4\%$ while Pattern patching yields $\lvert\text{CE}\rvert \le 0.36\%$.
5. **Zero Allocation:** Hot inference loop runs with zero dynamic typed array allocations.

```text
[PASS] Stored-logit parity: worst |diff| = 4.29e-6 (< 1e-4)
Causal summary (demos): min Values@carrier CE = 91.4% | min Head CE = 93.1% | min L0Head@carrier CE = 77.2% | max |Pattern CE| = 0.36%
===========================================================
 ALL CHECKS PASSED
===========================================================
```

---

## Academic References

1. **Elhage, N., Nanda, N., Olsson, C., et al.** (2021). *A Mathematical Framework for Transformer Circuits*. Transformer Circuits Thread. [https://transformer-circuits.pub/2021/framework/index.html](https://transformer-circuits.pub/2021/framework/index.html)
2. **Olsson, C., Elhage, N., Nanda, N., et al.** (2022). *In-context Learning and Induction Heads*. Transformer Circuits Thread. [https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html)
3. **Meng, K., Bau, D., Andonian, A., & Belinkov, Y.** (2022). *Locating and Editing Factual Associations in GPT*. Advances in Neural Information Processing Systems (NeurIPS), 35.
4. **Pearl, J.** (2001). *Direct and Indirect Effects*. Proceedings of the Seventeenth Conference on Uncertainty in Artificial Intelligence (UAI), 411–420.
5. **Nanda, N., Chan, L., Lieberum, T., Smith, J., & Steinhardt, J.** (2023). *Progress measures for grokking via mechanistic interpretability*. ICLR 2023.

---

## Citation

If you use this explorable or engine in academic research, educational material, or technical work, please cite:

```bibtex
@software{raj2026inductionsurgery,
  author = {Raj, Aman},
  title = {Induction Surgery: Causal Mediation Analysis of Induction Heads in Pure Vanilla JavaScript},
  year = {2026},
  publisher = {GitHub},
  journal = {GitHub repository},
  howpublished = {\url{https://github.com/synthrakx/induction-surgery}}
}
```

---

## License

MIT License &copy; 2026&ndash;2027 Aman Raj (SYNTHRAKX). Open source and free for educational and research use.

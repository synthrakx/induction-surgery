# Induction Surgery: Causal Tracing in Toy Attention Networks

[![Live Demo](https://img.shields.io/badge/Live%20Demo-GitHub%20Pages-brightgreen?style=for-the-badge&logo=github)](https://synthrakx.github.io/induction-surgery/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg?style=for-the-badge)](LICENSE)
[![Zero External CDN](https://img.shields.io/badge/Dependencies-Zero%20External%20CDN-orange?style=for-the-badge)](index.html)
[![Pure Vanilla JS](https://img.shields.io/badge/Runtime-Pure%20Vanilla%20JS-yellow?style=for-the-badge)](transformer_engine.js)
[![Test Suite](https://img.shields.io/badge/Tests-All%20Checks%20Passed-success?style=for-the-badge)](test_engine.js)

**Live demo:** [https://synthrakx.github.io/induction-surgery/](https://synthrakx.github.io/induction-surgery/) · **License:** MIT · **Cost:** $0.00 (no CDN, no build step, no package manager)

An interactive, zero-dependency browser explorable that runs a real two-layer transformer in vanilla JavaScript and lets you perform causal activation patching on it live — splicing clean activations into a corrupted run to measure, component by component, which part of the attention head actually carries the copied token.

---

## Abstract

When a small transformer correctly completes the pattern $[A][B]\dots[A] \to [B]$ — predicting $[B]$ after a repeated $[A]$ — which internal component is responsible? Two hypotheses are plausible: the **routing hypothesis** (the attention pattern $A$ is corrupted, so the head "looks at the wrong place") or the **cargo hypothesis** (the value vectors $V$ are corrupted, so the head "carries the wrong payload"). Observational inspection of attention maps cannot distinguish these: both runs show a sharply focused attention row. Only an intervention can.

**Induction Surgery** turns this into a guided experiment. A 2-layer, 1-head-per-layer, attention-only Pre-LayerNorm transformer ($d_{\text{model}}=64$, $|V|=50$, $T=16$, 37,938 parameters) is trained on an induction-copying task and shipped as a 151,752-byte binary. In the browser, the visitor first commits to a prediction (Predict-First hypothesis gate), then patches individual activations — attention patterns $A^{(\ell)}$, value vectors $V^{(\ell)}$, and head outputs $z^{(\ell)} = A^{(\ell)} V^{(\ell)}$ at both layers — with a strength slider $\alpha \in [0, 1]$, and reads out the causal effect ($\text{CE}$) of each intervention in real time. 

The measured result is unambiguous: routing survives the corruption ($|\text{CE}_{\text{pattern}}| \le 0.36\%$) while the value cargo is destroyed and its restoration recovers the behaviour ($\text{CE}_{\text{values}@\text{carrier}} \ge 91.3\%$). Layer 0 is dissected with the same scalpel, revealing a prompt-dependent composition rather than a clean textbook "previous-token head".

The explorable is a single self-contained page: no frameworks, no fonts, no network calls beyond its own static assets, and a forward pass that allocates nothing (see [Zero-Allocation Systems Architecture](#zero-allocation-systems-architecture)).

---

## Measured Causal Dissection

Empirical results on the 10 shipped evaluation prompts (clean $\operatorname{argmax} = [B]$, corrupt $\operatorname{argmax} = [C]$; $\text{CE}$ defined in [Mathematical Formulation](#mathematical-formulation)). The carrier position is resolved dynamically as $\operatorname{argmax}_j A^{(1)}_{\text{qpos}, j}$ and differs from the nominal first-occurrence position $\text{bpos}$ in 7 of 10 prompts.

| Intervention (corrupt run $\leftarrow$ clean source, $\alpha = 1$) | Component isolated | Causal Effect | Interpretation |
| :--- | :--- | :---: | :--- |
| **Pattern $A^{(1)}$ at query** | Routing ($QK \to A$) | $|\text{CE}| \le 0.36\%$ | Routing survives corruption |
| **Values $V^{(1)}$ at carrier** | Cargo ($V \to OV$) | $91.3\text{--}98.9\%$ | Cargo carries the prediction |
| **Head output $z_1$ at query** | $OV$ circuit end-to-end | $93.2\text{--}98.2\%$ | Consistent with values result |
| **Pattern $A^{(0)}$ at carrier** | $L_0$ routing | $|\text{CE}| \le 3.5\%$ | $L_0$ routing also survives |
| **Head output $z_0$ at carrier** | $L_0$ output written to stream | $77.2\text{--}98.1\%$ | $L_0$ writes the feature $L_1$ reads |
| **Values $V^{(0)}$ at corrupted position** | $L_0$ cargo at the flipped token | $88.6\text{--}103.8\%$ | Restoring $L_0$ cargo restores the copy |
| **Values $V^{(0)}$ at carrier** | $L_0$ cargo at $L_1$'s attended site | $88.6\text{--}91.6\%$ (when carrier = corrupted site, else $0.0\%$) | Prompt-dependent composition |
| **Values $V^{(0)}$ strictly upstream of corruption** | Negative control | exactly $0.0\%$ | Those activations never saw the flipped token |

Two auxiliary checks make the null results meaningful: clean and corrupt pattern rows genuinely differ ($\sum_j |\Delta A| > 10^{-4}$, asserted per prompt), and an $\alpha = 1$ pattern patch reproduces the clean attention row to $<10^{-6}$ in both layers (patch efficacy), so a near-zero pattern $\text{CE}$ cannot be explained by a failed patch.

---

## Interactive Architectural Circuit Diagram
text

                tokens:  [BOS] [A] [B] . . . [A] -> ?
                            |
                            v
    x0 = W_E[tokens] + W_pos[positions]          residual stream
                            |
    +-----------------------+------------------------+
    |  LAYER 0 — context formation                   |
    |  h0 = LN(x0)                                   |
    |  (Q0,K0,V0) = h0 W_QKV^(0) + b_QKV^(0)         |  patch V0 here (pre-attention)
    |  A0 = softmax causal(Q0 K0^T / sqrt(64))       |  patch A0 here (post-softmax)
    |  z0 = A0 V0                                     |  patch z0 here (pre-W_O)
    |  x1 = x0 + z0 W_O^(0) + b_O^(0)                |
    +-----------------------+------------------------+
                            v
    +-----------------------+------------------------+
    |  LAYER 1 — induction copy                      |
    |  h1 = LN(x1)                                   |
    |  (Q1,K1,V1) = h1 W_QKV^(1) + b_QKV^(1)         |  patch V1 here (pre-attention)
    |  A1 = softmax causal(Q1 K1^T / sqrt(64))       |  patch A1 here (post-softmax)
    |  z1 = A1 V1                                     |  patch z1 here (pre-W_O)
    |  x2 = x1 + z1 W_O^(1) + b_O^(1)                |
    +-----------------------+------------------------+
                            |
                            v
    logits = LN(x2)[query] . W_E^T + b_U    (tied unembedding: W_U = W_E)
                            |
                            v
                argmax -> predicted next token [B]
text


Layer 1's keys and queries are computed from the residual stream after Layer 0 has written to it, so what the induction head can match depends on what Layer 0 encoded at each position. On the shipped prompts this composition is heterogeneous: when $L_1$'s carrier sits one position past the corrupted token, $L_0$ attends to its immediate predecessor ($0.80\text{--}0.84$); when the carrier sits on the corrupted token, $L_0$ attends mostly to itself ($0.67\text{--}0.68$); when it sits three positions past, $L_0$'s top key is the corrupted position itself ($0.50\text{--}0.64$). The explorable draws $L_0$'s actual measured $\operatorname{argmax}$ source for the current prompt (dashed cyan conduit) instead of asserting a uniform previous-token story.

---

## Mathematical Formulation

### 1. Residual Stream (Pre-LayerNorm, Attention-Only)
With $d = d_{\text{model}} = 64$:
$$x_0 = W_E[\text{tokens}] + W_{\text{pos}}[\text{pos}], \quad x_1 = x_0 + \text{Attn}^{(0)}(\text{LN}(x_0)), \quad x_2 = x_1 + \text{Attn}^{(1)}(\text{LN}(x_1))$$
$$\text{logits} = \text{LN}(x_2)(\text{query}) W_U^T + b_U, \quad W_U = W_E \text{ (tied)}$$

### 2. LayerNorm (Per Row, Biased Variance)
$$\mu = \frac{1}{d}\sum_{i=1}^d x_i, \quad \sigma^2 = \frac{1}{d}\sum_{i=1}^d (x_i - \mu)^2, \quad \text{LN}(x)_i = \frac{x_i - \mu}{\sqrt{\sigma^2 + \epsilon}}\,\gamma_i + \beta_i, \quad \epsilon = 10^{-5}$$

### 3. QKV Projection and Splitting
A single fused projection $W_{QKV} \in \mathbb{R}^{192 \times 64}$ is split by row blocks:
$$Q = W_{QKV}[0:64]\,h, \quad K = W_{QKV}[64:128]\,h, \quad V = W_{QKV}[128:192]\,h \quad \text{(biases split identically)}$$

### 4. Scaled Dot-Product Attention with Structural Causal Mask
$$\text{score}_{i, j} = \frac{Q_i \cdot K_j}{\sqrt{d_{\text{head}}}}, \quad d_{\text{head}} = 64, \quad A_{i, j} = \begin{cases} \frac{\exp(\text{score}_{i, j} - \max_k \text{score}_{i, k})}{\sum_{j' \le i} \exp(\text{score}_{i, j'} - \max_k \text{score}_{i, k})} & j \le i \\ 0 & j > i \end{cases}$$
$$\text{Attn}(h)_i = z_i = \sum_{j \le i} A_{i, j} V_j, \quad \text{then } z_i W_O + b_O \text{ is added to the residual stream}$$

The implementation applies the causal constraint structurally (scores are computed only for $j \le i$; masked entries are exactly $0$) with max-subtraction for numerical stability — there is no $-\infty$ in any buffer.

### 5. Activation Patching
A hook splices a source activation (from the clean run) into the current (corrupted) run at one intervention point, linearly interpolated by $\alpha \in [0, 1]$:
$$\text{act}_{\text{blended}} = (1 - \alpha)\,\text{act}_{\text{corrupt-run}} + \alpha\,\text{act}_{\text{clean-source}}$$
so $\alpha = 0$ reproduces the corrupted run bit-exactly and $\alpha = 1$ splices the clean activation in full. 

Intervention points:
- `pattern`: post-softmax row $A^{(\ell)}$ at position `pos`.
- `values`: pre-attention $V^{(\ell)}$ at each of `positions`.
- `head` (*alias* `headOutput`): pre-projection head output $z^{(\ell)} = A^{(\ell)} V^{(\ell)}$ at `pos`.

Because convex blends of two probability rows remain probability rows, pattern patches preserve $\sum_j A_{i, j} = 1$ for every $\alpha$.

### 6. Causal Effect
With logit difference $\text{LD} = \text{logit}(\text{clean target}) - \text{logit}(\text{corrupt target})$:
$$\text{CE} = \frac{\text{LD}_{\text{patched}} - \text{LD}_{\text{corrupt}}}{\text{LD}_{\text{clean}} - \text{LD}_{\text{corrupt}}}$$

$\text{CE} \in [0, 1]$ indicates full recovery of the clean behaviour; $\text{CE} \approx 0$ indicates the patched component is not causally responsible (values slightly above $100\%$ occur legitimately under constructive nonlinear patching).

---

## Zero-Allocation Systems Architecture

The inference hot path (`forwardPassWithHook` and its helpers `layerNormRow` / `computeLinear`) performs zero typed-array allocation, zero array slicing, and zero `.subarray()` view creation per forward pass. All tensor state lives in 22 pre-allocated `Float32Array` buffers created once per state object:

| Buffer group | Shapes | Purpose |
| :--- | :--- | :--- |
| `x0`, `x1`, `xFinal` | $3 \times (16 \times 64)$ | Residual stream after embedding / $L_0$ / $L_1$ |
| `ln0`, `ln1` | $2 \times (16 \times 64)$ | Pre-LN activations, per position |
| `q0`, `k0`, `v0`, `q1`, `k1`, `v1` | $6 \times (16 \times 64)$ | Per-position Q/K/V for both layers |
| `att0`, `att1` | $2 \times (16 \times 16)$ | Attention probability matrices (full $T \times T$, future entries $0$) |
| `z0`, `z1` | $2 \times (16 \times 64)$ | Head outputs $A^{(\ell)} V^{(\ell)}$, one dedicated row per position |
| `out0`, `out1` | $2 \times (16 \times 64)$ | $W_O$ projections before residual add |
| `lnFinalQ`, `tempHead`, `cleanHead` | $3 \times (64)$ | Final-LN query row; LN scratch (copied out per row before reuse) |
| `logits`, `probs` | $2 \times (50)$ | Output distribution at the query position |

### Key Design Points
- **Per-row persistence:** $z_0 / z_1$ rows are written at offset `pos * D_HEAD` and never overwritten by other positions, so multi-position analysis (heatmaps, conduits, patches at arbitrary positions) reads stable cached activations. The single LN scratch row is copied into its per-position buffer with `.set()` before reuse.
- **Raw index math:** All operations are offset arithmetic over flat buffers (`i * D_MODEL`, `j * MAX_SEQ_LEN`, etc.). Weights are addressed through one-time subarray views created at engine construction (the only `subarray` call in the file) — never during inference.
- **Strict validation without allocation:** `validateHook` uses indexed loops only (including an $O(n^2)$ duplicate-position check); error strings are constructed only on the throw path.
- **UMD module:** `transformer_engine.js` exports via AMD, CommonJS (`module.exports`), or browser global (`window.TransformerEngine`), so the identical file runs under Node.js (tests) and the browser (app).
- **Cross-realm safety:** Buffer validation uses `Object.prototype.toString.call(weightsBuffer) === '[object ArrayBuffer]'` rather than `instanceof`, which fails across iframe/worker/VM realms.
- **Reported latency (maintainer measurement, Node):** $\approx 0.36\text{ ms}$ median forward pass on a 12th Gen Intel Core i7-12650HX. Absolute timings are hardware-dependent; the test harness prints the CPU, platform, and Node version alongside its benchmark and explicitly warns against quoting timings without naming the machine.

---

## Frontend Graphics & Accessibility

- **HiDPI Canvas heatmaps:** Both attention matrices $A^{(0)}$ and $A^{(1)}$ render to `<canvas>` elements scaled by `window.devicePixelRatio` for crisp Retina/mobile output. Cells are drawn with raw index math from cached `att0`/`att1` buffers; pointer movement never triggers inference.
- **Keyboard & screen-reader access (WCAG 2.1 AA):** Canvases are `tabindex="0"` with `role="img"` and dynamic `aria-labels`. Arrow keys move a cell cursor (clamped to the causal triangle) and announce the cell weight through an `aria-live="polite"` readout (e.g. *"Layer 1 Q10 → K6 : 5.9%"*); non-arrow keys are untouched, preserving natural Tab order.
- **Dynamic Bézier conduits:** An SVG overlay draws quadratic Bézier arcs from token chips to heatmap-relevant positions: solid amber for the $L_1$ query → carrier path, dashed cyan for the $L_0$ argmax-source → carrier path. Chip layout centers are measured once per layout signature and cached with `ResizeObserver` invalidation. Below $768\text{px}$, arcs are replaced by compact text badges.
- **RAF-throttled inference:** Slider updates schedule at most one inference per animation frame (`requestAnimationFrame` coalescing).
- **Scrollytelling flow:** Stage 1 presents clean/corrupt baselines; Stage 2 (Predict-First) locks all patch modes until the visitor commits to Routing or Cargo; Stage 3 is the live scalpel with per-mode hints and CE meter; Stage 4 synthesises the verdict against the visitor's Stage 2 commitment.
- **Sandbox:** A 50-token palette, typed-ID entry, and a random prompt generator that samples distinct symbols without replacement, then self-checks with the live engine ($\le 30$ rolls) until clean $\to [B]$ and corrupt $\to [C]$ actually flip. All dynamic text is rendered via `textContent`/`createElement` (zero HTML-injection surface).

---

## Repository Layout
induction-surgery/
├── index.html # Interactive explorable (single file, inline CSS/JS)
├── transformer_engine.js # Zero-allocation Pre-LN transformer + causal hook engine (UMD)
├── test_engine.js # Node harness: SHA-256, parity, 22 boundary guards, 10 causal gates, PERF
├── weights.bin # 37,938 Float32 parameters, 151,752 bytes (SHA-256 below)
├── manifest.json # Tensor schema: names, shapes, offsets, lengths, SHA-256
├── demo_prompts.json # 10 evaluation prompt pairs with targets and stored logits
├── README.md # Technical documentation & causal interpretability report
├── LICENSE # MIT License
└── CITATION.cff # Citation metadata (CFF 1.2.0)

text


**Weights SHA-256:** `1a7b101876e394ab217348c316649cac05c44ec49f628d8fa45b8deefd7759d9`

---

## Quickstart & Local Execution

No build step, no package manager, no internet required. Cost: **$0.00**.

```bash
git clone https://github.com/synthrakx/induction-surgery.git
cd induction-surgery
Option 1 — Local Static Server (Recommended)
Because the page fetches its binary artifacts, file:// will not work due to CORS:

Bash

python -m http.server 8000
# Open http://localhost:8000/
Option 2 — Headless Node.js Execution
Bash

node test_engine.js   # Full verification suite
Validation Test Suite
Bash

node test_engine.js
The harness (test_engine.js) verifies, in order:

Artifact integrity: weights.bin, manifest.json, demo_prompts.json present; SHA-256 matches manifest.sha256.
Stored-logit parity: JS engine logits vs. stored logits in demo_prompts.json: worst 
∣
diff
∣
∣diff∣ must be 
<
10
−
4
<10 
−4
  (maintainer run: 
4.29
×
10
−
6
4.29×10 
−6
 ).
22 boundary throw guards: Empty sequence; token 
≥
50
≥50, 
<
0
<0, fractional, NaN, string; qpos OOB; 
T
>
16
T>16; invalid hook kind/layer/head; 
α
>
1
α>1, 
<
0
<0, NaN, 
∞
∞; value positions OOB, duplicate, or empty; fractional pattern position; hook with null srcState; srcState === outState aliasing.
10 causal mediation gates: Per prompt: clean/corrupt 
argmax
⁡
argmax correctness, carrier attention 
≥
0.85
≥0.85, 
α
=
1
α=1 pattern patch fidelity (
<
10
−
6
<10 
−6
 ), 
∣
CE
pattern
∣
≤
0.4
%
∣CE 
pattern
​
 ∣≤0.4%, 
CE
values
@
carrier
≥
91
%
CE 
values@carrier
​
 ≥91%, 
CE
head
≥
93
%
CE 
head
​
 ≥93%, 
L
0
L 
0
​
  pattern 
∣
CE
∣
≤
5
%
∣CE∣≤5%, 
CE
L
0
 head
@
carrier
≥
77
%
CE 
L 
0
​
  head@carrier
​
 ≥77%.
Latency benchmark (informational): Warmup + 200-run median/mean/p95 printed with machine telemetry.
Expected Terminal Output:

text

[PASS] Stored-logit parity: worst |diff| = 4.29e-6 (< 1e-4)
Causal summary (demos): min Values@carrier CE = 91.4% | min Head CE = 93.1% | min L0Head@carrier CE = 77.2% | max |Pattern CE| = 0.36%

===========================================================
 ALL CHECKS PASSED
===========================================================
Academic References
Elhage, N., Nanda, N., Olsson, C., Henighan, T., Joseph, N., Mann, B., Askell, A., Bai, Y., Chen, A., Conerly, T., et al. (2021). A Mathematical Framework for Transformer Circuits. Transformer Circuits Thread. Anthropic.
Olsson, C., Elhage, N., Nanda, N., Joseph, N., DasSarma, N., Henighan, T., Mann, B., Askell, A., Bai, Y., Chen, A., et al. (2022). In-context Learning and Induction Heads. Transformer Circuits Thread. Anthropic.
Citation
If you use this explorable in academic work, a blog post, or a research portfolio, please cite it using the metadata in CITATION.cff:

bibtex

@software{raj2027inductionsurgery,
  author = {Raj, Aman},
  title = {Induction Surgery: Interactive Mechanistic Interpretability of Two-Layer Transformer Induction Circuits},
  year = {2027},
  url = {https://synthrakx.github.io/induction-surgery/},
  version = {0.6.0}
}
License
MIT License · See LICENSE. Copyright © 2027 Aman Raj (@synthrakx).


***



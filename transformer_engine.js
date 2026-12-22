/**
 * Induction Surgery — Pure JS Pre-LN Transformer Engine (Production v0.6 Final: Layers 0+1 hooks)
 * Architecture: 2-Layer, 1-Head, Attention-Only Pre-LN (d_model=64, d_head=64, |V|=50, T=16)
 * Zero external dependencies. Hot path reuses pre-allocated state buffers only
 * (no typed-array views, objects, or closures are created per forward pass;
 *  hook validation uses indexed loops only).
 *
 * API
 *   const { createEngine } = require('./transformer_engine.js');   // Node
 *   // or window.TransformerEngine.createEngine(...) in the browser
 *   const engine = createEngine(weightsArrayBuffer, manifestObject);
 *   const clean = engine.createState();
 *   engine.forwardPassWithHook(tokens, qpos, hook|null, srcState|null, outState);
 *
 *   hook = { kind:'pattern'|'values'|'head'|'headOutput', layer:0|1, head:0,
 *            alpha:0..1, pos?:int, positions?:int[] }
 *   - 'pattern'  : post-softmax attention row at `pos` (default qpos) in the given layer.
 *   - 'values'   : V vectors at `positions` (required, non-empty, unique) in the given layer.
 *   - 'head'     : z = A·V head-concat vector at `pos` (default qpos), pre-W_O, in the given layer.
 *                  ('headOutput' alias accepted.) Layer-0 hooks (v0.5) enable causal tests of the
 *                  predecessor-formation circuit that feeds the Layer-1 induction head; fully
 *                  backward compatible — Layer-1 hooks behave exactly as before.
 *   Any hook requires a distinct srcState; violations THROW — hooks never silently no-op.
 */
(function (root, factory) {
    if (typeof define === 'function' && define.amd) {
        define([], factory);
    } else if (typeof module === 'object' && module.exports) {
        module.exports = factory();
    } else {
        root.TransformerEngine = factory();
    }
}(typeof self !== 'undefined' ? self : this, function () {
    'use strict';
    const D_MODEL = 64;
    const D_HEAD = 64;
    const VOCAB_SIZE = 50;
    const MAX_SEQ_LEN = 16;
    const SCALE = 1.0 / Math.sqrt(D_HEAD); // 0.125
    // Required tensors and their exact lengths, keyed by manifest name.
    const REQUIRED_TENSORS = {
        'embedding.token': 3200, 'embedding.position': 1024,
        'blocks.0.ln.gamma': 64, 'blocks.0.ln.beta': 64,
        'blocks.0.attn.qkv.weight': 12288, 'blocks.0.attn.qkv.bias': 192,
        'blocks.0.attn.out.weight': 4096, 'blocks.0.attn.out.bias': 64,
        'blocks.1.ln.gamma': 64, 'blocks.1.ln.beta': 64,
        'blocks.1.attn.qkv.weight': 12288, 'blocks.1.attn.qkv.bias': 192,
        'blocks.1.attn.out.weight': 4096, 'blocks.1.attn.out.bias': 64,
        'final_ln.gamma': 64, 'final_ln.beta': 64, 'unembedding.bias': 50
    };
    function createEngine(weightsBuffer, manifest) {
        // Realm-agnostic ArrayBuffer check (instanceof fails across iframe/worker realms).
        const bufTag = Object.prototype.toString.call(weightsBuffer);
        if (bufTag !== '[object ArrayBuffer]' && bufTag !== '[object SharedArrayBuffer]') {
            throw new Error('weightsBuffer must be an ArrayBuffer');
        }
        if (!manifest || typeof manifest !== 'object') {
            throw new Error('createEngine requires the parsed manifest object as the 2nd argument (it defines tensor offsets)');
        }
        const expectedBytes = manifest.total_bytes || (manifest.total_floats ? manifest.total_floats * 4 : 151752);
        if (weightsBuffer.byteLength !== expectedBytes) {
            throw new Error('Buffer size mismatch: expected ' + expectedBytes + ' bytes, received ' + weightsBuffer.byteLength);
        }
        if (!Array.isArray(manifest.tensors)) {
            throw new Error('manifest.tensors must be an array (see manifest.json: explorable-weights-v1)');
        }
        const floatView = new Float32Array(weightsBuffer);
        const weights = {};
        const tensorList = manifest.tensors;
        for (let ti = 0; ti < tensorList.length; ti++) {
            const t = tensorList[ti];
            const start = (t.offset_floats !== undefined) ? t.offset_floats : ((t.offset_bytes !== undefined) ? t.offset_bytes / 4 : 0);
            const numel = t.length || (t.shape ? t.shape.reduce(function (a, b) { return a * b; }, 1) : 0);
            weights[t.name] = floatView.subarray(start, start + numel); // one-time init views only
        }
        const names = Object.keys(REQUIRED_TENSORS);
        for (let ni = 0; ni < names.length; ni++) {
            const nm = names[ni];
            const w = weights[nm];
            if (!w) throw new Error('Manifest is missing required tensor "' + nm + '"');
            if (w.length !== REQUIRED_TENSORS[nm]) {
                throw new Error('Tensor "' + nm + '" has length ' + w.length + ', expected ' + REQUIRED_TENSORS[nm]);
            }
        }
        const wte = weights['embedding.token'];
        const wpe = weights['embedding.position'];
        const ln0Gamma = weights['blocks.0.ln.gamma'], ln0Beta = weights['blocks.0.ln.beta'];
        const qkv0W = weights['blocks.0.attn.qkv.weight'], qkv0B = weights['blocks.0.attn.qkv.bias'];
        const out0W = weights['blocks.0.attn.out.weight'], out0B = weights['blocks.0.attn.out.bias'];
        const ln1Gamma = weights['blocks.1.ln.gamma'], ln1Beta = weights['blocks.1.ln.beta'];
        const qkv1W = weights['blocks.1.attn.qkv.weight'], qkv1B = weights['blocks.1.attn.qkv.bias'];
        const out1W = weights['blocks.1.attn.out.weight'], out1B = weights['blocks.1.attn.out.bias'];
        const lnFGamma = weights['final_ln.gamma'], lnFBeta = weights['final_ln.beta'];
        const unembedB = weights['unembedding.bias'];
        function createState() {
            return {
                x0: new Float32Array(MAX_SEQ_LEN * D_MODEL),
                ln0: new Float32Array(MAX_SEQ_LEN * D_MODEL),
                q0: new Float32Array(MAX_SEQ_LEN * D_HEAD),
                k0: new Float32Array(MAX_SEQ_LEN * D_HEAD),
                v0: new Float32Array(MAX_SEQ_LEN * D_HEAD),
                att0: new Float32Array(MAX_SEQ_LEN * MAX_SEQ_LEN),
                z0: new Float32Array(MAX_SEQ_LEN * D_HEAD),
                out0: new Float32Array(MAX_SEQ_LEN * D_MODEL),
                x1: new Float32Array(MAX_SEQ_LEN * D_MODEL),
                ln1: new Float32Array(MAX_SEQ_LEN * D_MODEL),
                q1: new Float32Array(MAX_SEQ_LEN * D_HEAD),
                k1: new Float32Array(MAX_SEQ_LEN * D_HEAD),
                v1: new Float32Array(MAX_SEQ_LEN * D_HEAD),
                att1: new Float32Array(MAX_SEQ_LEN * MAX_SEQ_LEN),
                z1: new Float32Array(MAX_SEQ_LEN * D_HEAD),
                out1: new Float32Array(MAX_SEQ_LEN * D_MODEL),
                xFinal: new Float32Array(MAX_SEQ_LEN * D_MODEL),
                lnFinalQ: new Float32Array(D_MODEL),
                logits: new Float32Array(VOCAB_SIZE),
                probs: new Float32Array(VOCAB_SIZE),
                tempHead: new Float32Array(D_HEAD),
                cleanHead: new Float32Array(D_HEAD)
            };
        }
        function validateTokens(tokens) {
            if (!Array.isArray(tokens) && !(tokens instanceof Uint8Array) && !(tokens instanceof Int32Array)) {
                throw new Error('Tokens must be an array or typed array');
            }
            if (tokens.length === 0 || tokens.length > MAX_SEQ_LEN) {
                throw new Error('Token sequence length must be between 1 and ' + MAX_SEQ_LEN + ', got ' + tokens.length);
            }
            for (let i = 0; i < tokens.length; i++) {
                const tok = tokens[i];
                if (typeof tok !== 'number' || !Number.isInteger(tok) || tok < 0 || tok >= VOCAB_SIZE) {
                    throw new Error('Invalid token ID at index ' + i + ': ' + tok + '. Must be integer in [0, ' + (VOCAB_SIZE - 1) + ']');
                }
            }
        }
        // Returns the canonical kind ('pattern' | 'values' | 'head'); throws on any defect.
        function validateHook(hook, seqLen, q, srcState) {
            if (!hook) return null;
            if (typeof hook !== 'object') throw new Error('Hook must be an object');
            let kind = hook.kind;
            if (kind === 'headOutput') kind = 'head'; // documented alias
            if (kind !== 'values' && kind !== 'pattern' && kind !== 'head') {
                throw new Error('Invalid hook kind: "' + hook.kind + '". Expected "values", "pattern", or "head"');
            }
            if (hook.layer !== 0 && hook.layer !== 1) {
                throw new Error('Invalid hook layer: ' + hook.layer + '. Only layers 0 and 1 exist in this 2-layer model');
            }
            if (hook.head !== undefined && hook.head !== 0) {
                throw new Error('Invalid hook head: ' + hook.head + '. Engine has 1 head (head index 0)');
            }
            if (typeof hook.alpha !== 'number' || !Number.isFinite(hook.alpha) || hook.alpha < 0.0 || hook.alpha > 1.0) {
                throw new Error('Hook alpha must be a finite number in [0.0, 1.0], received: ' + hook.alpha);
            }
            if (!srcState || !srcState.v0 || !srcState.v1 || !srcState.att0 || !srcState.att1 || !srcState.z0 || !srcState.z1) {
                throw new Error('A valid srcState (from engine.createState()) is required for hook kind "' + kind + '" — interventions never silently no-op');
            }
            if (kind === 'pattern' || kind === 'head') {
                const p = (hook.pos === undefined) ? q : hook.pos;
                if (!Number.isInteger(p) || p < 0 || p >= seqLen) {
                    throw new Error('Hook pos must be integer in [0, ' + (seqLen - 1) + '], received: ' + hook.pos);
                }
            }
            if (kind === 'values') {
                if (!Array.isArray(hook.positions) || hook.positions.length === 0) {
                    throw new Error('Hook positions must be a non-empty array of integer indices');
                }
                for (let a = 0; a < hook.positions.length; a++) {
                    const p = hook.positions[a];
                    if (!Number.isInteger(p) || p < 0 || p >= seqLen) {
                        throw new Error('Invalid value position ' + p + '. Must be integer in [0, ' + (seqLen - 1) + ']');
                    }
                    for (let b = 0; b < a; b++) {
                        if (hook.positions[b] === p) throw new Error('Duplicate value position ' + p + ' (would double-blend)');
                    }
                }
            }
            return kind;
        }
        function layerNormRow(out, outOffset, inArr, inOffset, gamma, beta, dim) {
            let sum = 0.0;
            for (let i = 0; i < dim; i++) sum += inArr[inOffset + i];
            const mean = sum / dim;
            let varSum = 0.0;
            for (let i = 0; i < dim; i++) {
                const diff = inArr[inOffset + i] - mean;
                varSum += diff * diff;
            }
            const invStd = 1.0 / Math.sqrt((varSum / dim) + 1e-5);
            for (let i = 0; i < dim; i++) {
                out[outOffset + i] = ((inArr[inOffset + i] - mean) * invStd) * gamma[i] + beta[i];
            }
        }
        function computeLinear(out, outOffset, vec, vecOffset, weight, bias, outDim, inDim) {
            for (let j = 0; j < outDim; j++) {
                let s = bias ? bias[j] : 0.0;
                const wOff = j * inDim;
                for (let i = 0; i < inDim; i++) s += vec[vecOffset + i] * weight[wOff + i];
                out[outOffset + j] = s;
            }
        }
        function forwardPassWithHook(tokens, qpos, hook, srcState, outState) {
            validateTokens(tokens);
            const N = tokens.length;
            const q = (qpos !== undefined && qpos !== null) ? qpos : N - 1;
            if (!Number.isInteger(q) || q < 0 || q >= N) {
                throw new Error('Invalid query position: ' + qpos + '. Must be integer in [0, ' + (N - 1) + ']');
            }
            const kind = validateHook(hook, N, q, srcState);
            const hookLayer = hook ? hook.layer : 1;
            if (hook && srcState === outState) {
                throw new Error('srcState and outState must be distinct state instances during intervention');
            }
            const state = outState || createState();
            const alpha = hook ? hook.alpha : 0.0;
            const patchPos = (kind === 'pattern' || kind === 'head')
                ? ((hook.pos === undefined) ? q : hook.pos) : -1;
            // 1. Embedding + positional embedding
            for (let i = 0; i < N; i++) {
                const tok = tokens[i];
                const wteOff = tok * D_MODEL, wpeOff = i * D_MODEL, xOff = i * D_MODEL;
                for (let d = 0; d < D_MODEL; d++) state.x0[xOff + d] = wte[wteOff + d] + wpe[wpeOff + d];
            }
            // 2. Layer 0: Pre-LN -> QKV -> causal attention -> z0 -> W_O -> residual
            for (let i = 0; i < N; i++) {
                const off = i * D_MODEL;
                layerNormRow(state.tempHead, 0, state.x0, off, ln0Gamma, ln0Beta, D_MODEL);
                state.ln0.set(state.tempHead, off);
                for (let d = 0; d < D_HEAD; d++) {
                    let dotQ = qkv0B[d], dotK = qkv0B[64 + d], dotV = qkv0B[128 + d];
                    const wOffQ = d * D_MODEL, wOffK = (64 + d) * D_MODEL, wOffV = (128 + d) * D_MODEL;
                    for (let k = 0; k < D_MODEL; k++) {
                        const val = state.ln0[off + k];
                        dotQ += val * qkv0W[wOffQ + k];
                        dotK += val * qkv0W[wOffK + k];
                        dotV += val * qkv0W[wOffV + k];
                    }
                    state.q0[off + d] = dotQ; state.k0[off + d] = dotK; state.v0[off + d] = dotV;
                }
            }
            // Hook: values in Layer 0 (predecessor-formation circuit test)
            if (kind === 'values' && hookLayer === 0) {
                for (let pi = 0; pi < hook.positions.length; pi++) {
                    const vOff = hook.positions[pi] * D_HEAD;
                    for (let d = 0; d < D_HEAD; d++) {
                        state.v0[vOff + d] = (1.0 - alpha) * state.v0[vOff + d] + alpha * srcState.v0[vOff + d];
                    }
                }
            }
            for (let i = 0; i < N; i++) {
                const qOff = i * D_HEAD, attRowOff = i * MAX_SEQ_LEN;
                let maxVal = -Infinity;
                for (let j = 0; j <= i; j++) {
                    const kOff = j * D_HEAD;
                    let dot = 0.0;
                    for (let d = 0; d < D_HEAD; d++) dot += state.q0[qOff + d] * state.k0[kOff + d];
                    const score = dot * SCALE;
                    state.att0[attRowOff + j] = score;
                    if (score > maxVal) maxVal = score;
                }
                let sumExp = 0.0;
                for (let j = 0; j <= i; j++) {
                    const e = Math.exp(state.att0[attRowOff + j] - maxVal);
                    state.att0[attRowOff + j] = e; sumExp += e;
                }
                const invSum = 1.0 / sumExp;
                for (let j = 0; j <= i; j++) state.att0[attRowOff + j] *= invSum;
                for (let j = i + 1; j < MAX_SEQ_LEN; j++) state.att0[attRowOff + j] = 0.0;
                // Hook: pattern in Layer 0 (patch the carrier row's routing)
                if (kind === 'pattern' && hookLayer === 0 && i === patchPos) {
                    for (let j = 0; j <= i; j++) {
                        state.att0[attRowOff + j] = (1.0 - alpha) * state.att0[attRowOff + j] + alpha * srcState.att0[attRowOff + j];
                    }
                }
                const zOff = i * D_HEAD;
                for (let d = 0; d < D_HEAD; d++) {
                    let s = 0.0;
                    for (let j = 0; j <= i; j++) s += state.att0[attRowOff + j] * state.v0[j * D_HEAD + d];
                    state.z0[zOff + d] = s;
                }
                // Hook: head (z0) in Layer 0
                if (kind === 'head' && hookLayer === 0 && i === patchPos) {
                    for (let d = 0; d < D_HEAD; d++) {
                        state.z0[zOff + d] = (1.0 - alpha) * state.z0[zOff + d] + alpha * srcState.z0[zOff + d];
                    }
                }
                computeLinear(state.out0, i * D_MODEL, state.z0, zOff, out0W, out0B, D_MODEL, D_HEAD);
                for (let d = 0; d < D_MODEL; d++) {
                    state.x1[i * D_MODEL + d] = state.x0[i * D_MODEL + d] + state.out0[i * D_MODEL + d];
                }
            }
            // 3. Layer 1: Pre-LN -> QKV -> (values hook) -> causal attention -> (pattern hook)
            //    -> z1 -> (head hook on z1) -> W_O -> residual
            for (let i = 0; i < N; i++) {
                const off = i * D_MODEL;
                layerNormRow(state.tempHead, 0, state.x1, off, ln1Gamma, ln1Beta, D_MODEL);
                state.ln1.set(state.tempHead, off);
                for (let d = 0; d < D_HEAD; d++) {
                    let dotQ = qkv1B[d], dotK = qkv1B[64 + d], dotV = qkv1B[128 + d];
                    const wOffQ = d * D_MODEL, wOffK = (64 + d) * D_MODEL, wOffV = (128 + d) * D_MODEL;
                    for (let k = 0; k < D_MODEL; k++) {
                        const val = state.ln1[off + k];
                        dotQ += val * qkv1W[wOffQ + k];
                        dotK += val * qkv1W[wOffK + k];
                        dotV += val * qkv1W[wOffV + k];
                    }
                    state.q1[off + d] = dotQ; state.k1[off + d] = dotK; state.v1[off + d] = dotV;
                }
            }
            if (kind === 'values' && hookLayer === 1) {
                for (let pi = 0; pi < hook.positions.length; pi++) {
                    const vOff = hook.positions[pi] * D_HEAD;
                    for (let d = 0; d < D_HEAD; d++) {
                        state.v1[vOff + d] = (1.0 - alpha) * state.v1[vOff + d] + alpha * srcState.v1[vOff + d];
                    }
                }
            }
            for (let i = 0; i < N; i++) {
                const qOff = i * D_HEAD, attRowOff = i * MAX_SEQ_LEN;
                let maxVal = -Infinity;
                for (let j = 0; j <= i; j++) {
                    const kOff = j * D_HEAD;
                    let dot = 0.0;
                    for (let d = 0; d < D_HEAD; d++) dot += state.q1[qOff + d] * state.k1[kOff + d];
                    const score = dot * SCALE;
                    state.att1[attRowOff + j] = score;
                    if (score > maxVal) maxVal = score;
                }
                let sumExp = 0.0;
                for (let j = 0; j <= i; j++) {
                    const e = Math.exp(state.att1[attRowOff + j] - maxVal);
                    state.att1[attRowOff + j] = e; sumExp += e;
                }
                const invSum = 1.0 / sumExp;
                for (let j = 0; j <= i; j++) state.att1[attRowOff + j] *= invSum;
                for (let j = i + 1; j < MAX_SEQ_LEN; j++) state.att1[attRowOff + j] = 0.0;
                if (kind === 'pattern' && hookLayer === 1 && i === patchPos) {
                    for (let j = 0; j <= i; j++) {
                        state.att1[attRowOff + j] = (1.0 - alpha) * state.att1[attRowOff + j] + alpha * srcState.att1[attRowOff + j];
                    }
                }
                const zOff = i * D_HEAD;
                for (let d = 0; d < D_HEAD; d++) {
                    let s = 0.0;
                    for (let j = 0; j <= i; j++) s += state.att1[attRowOff + j] * state.v1[j * D_HEAD + d];
                    state.z1[zOff + d] = s;
                }
                if (kind === 'head' && hookLayer === 1 && i === patchPos) {
                    for (let d = 0; d < D_HEAD; d++) {
                        state.z1[zOff + d] = (1.0 - alpha) * state.z1[zOff + d] + alpha * srcState.z1[zOff + d];
                    }
                }
                computeLinear(state.out1, i * D_MODEL, state.z1, zOff, out1W, out1B, D_MODEL, D_HEAD);
                for (let d = 0; d < D_MODEL; d++) {
                    state.xFinal[i * D_MODEL + d] = state.x1[i * D_MODEL + d] + state.out1[i * D_MODEL + d];
                }
            }
            // 4. Final LayerNorm (query row only) + tied unembedding + bias; softmax for probs.
            const qOff = q * D_MODEL;
            layerNormRow(state.lnFinalQ, 0, state.xFinal, qOff, lnFGamma, lnFBeta, D_MODEL);
            let maxLogit = -Infinity;
            for (let v = 0; v < VOCAB_SIZE; v++) {
                let dot = unembedB[v];
                const vOff = v * D_MODEL;
                for (let d = 0; d < D_MODEL; d++) dot += state.lnFinalQ[d] * wte[vOff + d];
                state.logits[v] = dot;
                if (dot > maxLogit) maxLogit = dot;
            }
            let sumExp = 0.0;
            for (let v = 0; v < VOCAB_SIZE; v++) {
                const e = Math.exp(state.logits[v] - maxLogit);
                state.probs[v] = e; sumExp += e;
            }
            const invSum = 1.0 / sumExp;
            for (let v = 0; v < VOCAB_SIZE; v++) state.probs[v] *= invSum;
            return state;
        }
        return {
            createState: createState,
            forwardPassWithHook: forwardPassWithHook,
            D_MODEL: D_MODEL,
            D_HEAD: D_HEAD,
            VOCAB_SIZE: VOCAB_SIZE,
            MAX_SEQ_LEN: MAX_SEQ_LEN
        };
    }
    return { createEngine: createEngine };
}));

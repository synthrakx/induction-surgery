/**
 * Test harness — Induction Surgery production engine.
 * Verifies: SHA-256 manifest integrity, stored-logit parity, strict boundary
 * validation (incl. no-silent-no-op hook rules), per-prompt causal mediation
 * gates, and a warmup-stabilised latency benchmark (reported, not gated:
 * absolute ms are hardware-dependent).
 * Run:  node test_engine.js     (weights.bin, manifest.json, demo_prompts.json must sit beside it)
 */
'use strict';
const fs = require('fs');
const path = require('path');
const crypto = require('crypto');
const { createEngine } = require('./transformer_engine.js');
const DIR = __dirname;
const manifestPath = path.join(DIR, 'manifest.json');
const weightsPath = path.join(DIR, 'weights.bin');
const promptsPath = path.join(DIR, 'demo_prompts.json');
function assert(cond, message) {
    if (!cond) { console.error('[FAIL] ' + message); process.exit(1); }
}
function argmax(arr) {
    let b = 0;
    for (let i = 1; i < arr.length; i++) if (arr[i] > arr[b]) b = i;
    return b;
}
function runTests() {
    console.log('===========================================================');
    console.log(' Induction Surgery — Production Engine Integrity & Causal Audit');
    console.log('===========================================================');
    assert(fs.existsSync(manifestPath), 'manifest.json exists');
    assert(fs.existsSync(weightsPath), 'weights.bin exists (151,752 bytes expected)');
    assert(fs.existsSync(promptsPath), 'demo_prompts.json exists');
    const manifest = JSON.parse(fs.readFileSync(manifestPath, 'utf8'));
    const weightsBuffer = fs.readFileSync(weightsPath);
    const expectedBytes = manifest.total_bytes || (manifest.total_floats ? manifest.total_floats * 4 : 151752);
    assert(weightsBuffer.length === expectedBytes,
        'weights.bin size (' + weightsBuffer.length + ') === manifest bytes (' + expectedBytes + ')');
    const hash = crypto.createHash('sha256').update(weightsBuffer).digest('hex');
    assert(hash === manifest.sha256, 'SHA-256 mismatch: manifest ' + manifest.sha256 + ' vs file ' + hash);
    console.log('[PASS] SHA-256 verified: ' + hash);
    const engine = createEngine(
        weightsBuffer.buffer.slice(weightsBuffer.byteOffset, weightsBuffer.byteOffset + weightsBuffer.byteLength),
        manifest);
    const promptsData = JSON.parse(fs.readFileSync(promptsPath, 'utf8'));
    const prompts = Array.isArray(promptsData) ? promptsData : (promptsData.prompts || []);
    assert(prompts.length >= 10, 'expected >= 10 demo prompts, got ' + prompts.length);
    console.log('[PASS] Loaded ' + prompts.length + ' demo prompts.\n');
    // ---- Boundary validation: every defect must throw (never silently no-op) ----
    console.log('--- Boundary validation ---');
    const dummy = engine.createState();
    const expectThrow = function (fn, desc) {
        let threw = false;
        try { fn(); } catch (e) { threw = true; }
        assert(threw, 'expected throw: ' + desc);
        console.log('[PASS] throws: ' + desc);
    };
    expectThrow(() => engine.forwardPassWithHook([], 0, null, null, dummy), 'empty sequence');
    expectThrow(() => engine.forwardPassWithHook([1, 2, 99], 2, null, null, dummy), 'token > 49');
    expectThrow(() => engine.forwardPassWithHook([1, 2, -1], 2, null, null, dummy), 'negative token');
    expectThrow(() => engine.forwardPassWithHook([1, 2, 1.5], 2, null, null, dummy), 'fractional token');
    expectThrow(() => engine.forwardPassWithHook([NaN], 0, null, null, dummy), 'NaN token');
    expectThrow(() => engine.forwardPassWithHook('abc', 0, null, null, dummy), 'string tokens');
    expectThrow(() => engine.forwardPassWithHook([1, 2, 3], 5, null, null, dummy), 'qpos >= T');
    expectThrow(() => engine.forwardPassWithHook(new Int32Array(17), 0, null, null, dummy), 'T > 16');
    expectThrow(() => engine.forwardPassWithHook([1, 2, 3], 2, { kind: 'invalid', layer: 1, alpha: 1 }, dummy, engine.createState()), 'invalid hook kind');
    expectThrow(() => engine.forwardPassWithHook([1, 2, 3], 2, { kind: 'values', layer: 2, alpha: 1, positions: [0] }, dummy, engine.createState()), 'hook layer 2 (does not exist)');
    expectThrow(() => engine.forwardPassWithHook([1, 2, 3], 2, { kind: 'values', layer: -1, alpha: 1, positions: [0] }, dummy, engine.createState()), 'hook layer -1');
    expectThrow(() => engine.forwardPassWithHook([1, 2, 3], 2, { kind: 'values', layer: 1, head: 9, alpha: 1, positions: [0] }, dummy, engine.createState()), 'hook head 9');
    expectThrow(() => engine.forwardPassWithHook([1, 2, 3], 2, { kind: 'values', layer: 1, alpha: 1.5, positions: [0] }, dummy, engine.createState()), 'alpha > 1');
    expectThrow(() => engine.forwardPassWithHook([1, 2, 3], 2, { kind: 'values', layer: 1, alpha: -0.2, positions: [0] }, dummy, engine.createState()), 'alpha < 0');
    expectThrow(() => engine.forwardPassWithHook([1, 2, 3], 2, { kind: 'values', layer: 1, alpha: NaN, positions: [0] }, dummy, engine.createState()), 'NaN alpha');
    expectThrow(() => engine.forwardPassWithHook([1, 2, 3], 2, { kind: 'values', layer: 1, alpha: Infinity, positions: [0] }, dummy, engine.createState()), 'Infinite alpha');
    expectThrow(() => engine.forwardPassWithHook([1, 2, 3], 2, { kind: 'values', layer: 1, alpha: 1, positions: [99] }, dummy, engine.createState()), 'value position OOB');
    expectThrow(() => engine.forwardPassWithHook([1, 2, 3], 2, { kind: 'values', layer: 1, alpha: 1, positions: [1, 1] }, dummy, engine.createState()), 'duplicate value positions');
    expectThrow(() => engine.forwardPassWithHook([1, 2, 3], 2, { kind: 'values', layer: 1, alpha: 1, positions: [] }, dummy, engine.createState()), 'empty value positions');
    expectThrow(() => engine.forwardPassWithHook([1, 2, 3], 2, { kind: 'pattern', layer: 1, alpha: 1, pos: 1.5 }, dummy, engine.createState()), 'fractional pattern pos');
    expectThrow(() => engine.forwardPassWithHook([1, 2, 3], 2, { kind: 'pattern', layer: 1, alpha: 1 }, null, engine.createState()), 'hook with null srcState (must not silently no-op)');
    expectThrow(() => engine.forwardPassWithHook([1, 2, 3], 2, { kind: 'values', layer: 1, alpha: 1, positions: [0] }, dummy.createState ? dummy : dummy, dummy), 'srcState === outState');
    // ---- Causal mediation per prompt ----
    console.log('\n--- Causal mediation (10 demos) ---');
    const cleanState = engine.createState();
    const corruptState = engine.createState();
    const workState = engine.createState();
    let minValCE = 1, minHeadCE = 1, minL0HeadCE = 1, maxPatAbsCE = 0, worstLogitDiff = 0;
    prompts.forEach((p, idx) => {
        const qpos = p.qpos;
        const ct = p.clean_target, rt = p.corrupt_target;
        engine.forwardPassWithHook(p.tokens, qpos, null, null, cleanState);
        engine.forwardPassWithHook(p.corrupt_tokens, qpos, null, null, corruptState);
        assert(argmax(cleanState.logits) === ct, 'prompt ' + idx + ': clean argmax !== clean_target');
        assert(argmax(corruptState.logits) === rt, 'prompt ' + idx + ': corrupt argmax !== corrupt_target');
        if (Array.isArray(p.clean_logits) && Array.isArray(p.corrupt_logits)) {
            for (let v = 0; v < 50; v++) {
                worstLogitDiff = Math.max(worstLogitDiff,
                    Math.abs(cleanState.logits[v] - p.clean_logits[v]),
                    Math.abs(corruptState.logits[v] - p.corrupt_logits[v]));
            }
        }
        const ldClean = cleanState.logits[ct] - cleanState.logits[rt];
        const ldCorrupt = corruptState.logits[ct] - corruptState.logits[rt];
        assert(ldClean > ldCorrupt, 'prompt ' + idx + ': clean LD must exceed corrupt LD');
        const ceOf = function () {
            const ld = workState.logits[ct] - workState.logits[rt];
            return (ld - ldCorrupt) / (ldClean - ldCorrupt);
        };
        // Dynamic carrier: argmax of clean Layer-1 attention at the query row.
        let carrierPos = 0, maxAtt = -1;
        for (let j = 0; j <= qpos; j++) {
            const a = cleanState.att1[qpos * 16 + j];
            if (a > maxAtt) { maxAtt = a; carrierPos = j; }
        }
        assert(maxAtt >= 0.85, 'prompt ' + idx + ': carrier attention ' + maxAtt.toFixed(3) + ' < 0.85');
        // Pattern (QK): clean vs corrupt rows must genuinely differ (non-tautological precondition),
        // and an alpha=1 patch must reproduce the clean row exactly (efficacy, not a no-op).
        let patDiff = 0;
        for (let j = 0; j <= qpos; j++) {
            patDiff += Math.abs(cleanState.att1[qpos * 16 + j] - corruptState.att1[qpos * 16 + j]);
        }
        assert(patDiff > 1e-4, 'prompt ' + idx + ': clean/corrupt pattern rows identical — patch test would be vacuous');
        engine.forwardPassWithHook(p.corrupt_tokens, qpos, { kind: 'pattern', layer: 1, pos: qpos, alpha: 1.0 }, cleanState, workState);
        let rowErr = 0;
        for (let j = 0; j <= qpos; j++) {
            rowErr = Math.max(rowErr, Math.abs(workState.att1[qpos * 16 + j] - cleanState.att1[qpos * 16 + j]));
        }
        assert(rowErr < 1e-6, 'prompt ' + idx + ': alpha=1 pattern patch did not reproduce clean row (err ' + rowErr + ')');
        const patCE = ceOf();
        maxPatAbsCE = Math.max(maxPatAbsCE, Math.abs(patCE));
        assert(Math.abs(patCE) <= 0.004, 'prompt ' + idx + ': pattern CE ' + patCE.toFixed(4) + ' exceeds 0.004 (advertised max |CE| 0.36%)');
        // Values (V) at the carrier position only.
        engine.forwardPassWithHook(p.corrupt_tokens, qpos, { kind: 'values', layer: 1, positions: [carrierPos], alpha: 1.0 }, cleanState, workState);
        const valCE = ceOf();
        minValCE = Math.min(minValCE, valCE);
        assert(valCE >= 0.91, 'prompt ' + idx + ': values@carrier CE ' + valCE.toFixed(4) + ' < 0.91 (advertised min 91.3%)');
        // Head (OV): z at the query position.
        engine.forwardPassWithHook(p.corrupt_tokens, qpos, { kind: 'head', layer: 1, head: 0, alpha: 1.0 }, cleanState, workState);
        const headCE = ceOf();
        minHeadCE = Math.min(minHeadCE, headCE);
        assert(headCE >= 0.93, 'prompt ' + idx + ': head CE ' + headCE.toFixed(4) + ' < 0.93 (advertised min 93.1%)');
        // Layer 0 (v0.5 extension): pattern patch at the carrier must reproduce the clean
        // att0 row and still recover ~nothing; head (z0) patch at the carrier must recover
        // the majority of the effect (measured min 77.2% on shipped demos).
        engine.forwardPassWithHook(p.corrupt_tokens, qpos, { kind: 'pattern', layer: 0, pos: carrierPos, alpha: 1.0 }, cleanState, workState);
        let rowErr0 = 0;
        for (let j = 0; j <= carrierPos; j++) {
            rowErr0 = Math.max(rowErr0, Math.abs(workState.att0[carrierPos * 16 + j] - cleanState.att0[carrierPos * 16 + j]));
        }
        assert(rowErr0 < 1e-6, 'prompt ' + idx + ': alpha=1 L0 pattern patch did not reproduce clean att0 row (err ' + rowErr0 + ')');
        const l0PatCE = ceOf();
        assert(Math.abs(l0PatCE) <= 0.05, 'prompt ' + idx + ': L0 pattern CE ' + l0PatCE.toFixed(4) + ' exceeds 0.05');
        engine.forwardPassWithHook(p.corrupt_tokens, qpos, { kind: 'head', layer: 0, pos: carrierPos, alpha: 1.0 }, cleanState, workState);
        const l0HeadCE = ceOf();
        minL0HeadCE = Math.min(minL0HeadCE, l0HeadCE);
        assert(l0HeadCE >= 0.77, 'prompt ' + idx + ': L0 head@carrier CE ' + l0HeadCE.toFixed(4) + ' < 0.77 (advertised min 77.0%)');
        console.log('[PASS] prompt ' + idx + ': carrier@' + carrierPos + ' (' + (maxAtt * 100).toFixed(1) + '%)' +
            ' | Pat CE ' + (patCE * 100).toFixed(2) + '% | Val CE ' + (valCE * 100).toFixed(1) +
            '% | Head CE ' + (headCE * 100).toFixed(1) + '%');
    });
    assert(worstLogitDiff < 1e-4, 'stored-logit parity worst diff ' + worstLogitDiff + ' >= 1e-4 (wrong binary?)');
    console.log('[PASS] Stored-logit parity: worst |diff| = ' + worstLogitDiff.toExponential(2) + ' (< 1e-4)');
    console.log('Causal summary (demos): min Values@carrier CE = ' + (minValCE * 100).toFixed(1) +
        '% | min Head CE = ' + (minHeadCE * 100).toFixed(1) + '% | min L0Head@carrier CE = ' + (minL0HeadCE * 100).toFixed(1) +
        '% | max |Pattern CE| = ' + (maxPatAbsCE * 100).toFixed(2) + '%');
    // ---- Latency benchmark (informational; hardware-dependent) ----
    console.log('\n--- Latency benchmark (informational) ---');
    const p0 = prompts[0];
    const bench = engine.createState();
    for (let i = 0; i < 50; i++) engine.forwardPassWithHook(p0.tokens, p0.qpos, null, null, bench);
    const RUNS = 200;
    const times = new Float64Array(RUNS);
    for (let i = 0; i < RUNS; i++) {
        const t0 = process.hrtime.bigint();
        engine.forwardPassWithHook(p0.tokens, p0.qpos, null, null, bench);
        times[i] = Number(process.hrtime.bigint() - t0) / 1e6;
    }
    times.sort();
    const median = times[Math.floor(RUNS / 2)];
    const p95 = times[Math.floor(RUNS * 0.95)];
    let sum = 0;
    for (let i = 0; i < RUNS; i++) sum += times[i];
    console.log('[PERF] warmup 50 | runs ' + RUNS + ' | median ' + median.toFixed(3) +
        ' ms | mean ' + (sum / RUNS).toFixed(3) + ' ms | p95 ' + p95.toFixed(3) + ' ms');
    const os = require('os');
    const cpuModel = (os.cpus()[0] && os.cpus()[0].model) || 'unknown CPU';
    console.log('[PERF] Machine: ' + cpuModel + ' | ' + process.platform + '/' + process.arch + ' | Node ' + process.version);
    console.log('[PERF] NOTE: absolute ms depend on CPU/browser; do not quote cross-machine without naming the machine.');
    console.log('\n===========================================================');
    console.log(' ALL CHECKS PASSED');
    console.log('===========================================================');
}
try {
    runTests();
} catch (err) {
    console.error('\n[FATAL] ' + err.message);
    process.exit(1);
}

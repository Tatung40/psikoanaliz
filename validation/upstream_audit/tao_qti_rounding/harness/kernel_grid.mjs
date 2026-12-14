// Prints "value|mode|figures|kernel" for a deterministic grid (independent check: oracle.py with Python Decimal).
const round = process.env.ENGINE_FROM_OPERATOR ? ((m) => (v, f, mode) => m.engines[mode](v, f))((await import('taoQtiItem/scoring/processor/expressions/operators/roundTo')).default) : (await import(process.env.TAO_SRC + '/scoring/processor/expressions/operators/utils/round.js')).default;
const vals = [];
for (const k of [-6, -3, 0, 2, 300]) for (let m = 1; m <= 3000; m++) for (const s of [1, -1]) vals.push(s * Number(`${m}e${k - 3}`));
vals.push(0, Number.MAX_VALUE, -Number.MAX_VALUE, Number.MIN_VALUE, 2.2250738585072014e-308, 0.1 + 0.2, 1.005, 2.675, 1.0000000000000002, 9007199254740993, 0.9999999999999999);
const out = [];
for (const v of vals) for (const [mode, figs] of [['significantFigures', [1, 2, 3, 4, 17]], ['decimalPlaces', [0, 1, 2, 3, 4, 20]]]) for (const f of figs) out.push(`${v}|${mode}|${f}|${round(v, f, mode)}`);
console.log(out.join('\n'));

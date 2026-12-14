// Runs the upstream AMD/QUnit test files in Node: node --import ./register.mjs run_qunit.mjs <test.js>...
import { createRequire } from 'node:module';
import { readFileSync } from 'node:fs';
const require = createRequire(import.meta.url);
const QUnit = require('qunit'); globalThis.QUnit = QUnit; QUnit.config.autostart = false;
QUnit.cases = { init: data => ({ test: (name, fn) => data.forEach(d => QUnit.test(name + (d.title || ''), a => fn(d, a))) }) };
const loads = [];
globalThis.define = (deps, factory) => loads.push(Promise.all(deps.map(d => import(d))).then(m => factory(...m.map(x => x.default ?? x))));
for (const f of process.argv.slice(2)) { new Function('define', readFileSync(f, 'utf8'))(globalThis.define); }
await Promise.all(loads);
let failed = [];
QUnit.on('testEnd', t => { if (t.status === 'failed') failed.push(t.name + ': ' + t.errors.map(e => JSON.stringify(e.actual) + ' != ' + JSON.stringify(e.expected)).join('; ')); });
QUnit.on('runEnd', r => { failed.forEach(x => console.log('FAIL', x)); console.log(`tests ${r.testCounts.total} passed ${r.testCounts.passed} failed ${r.testCounts.failed}`); process.exitCode = r.testCounts.failed ? 1 : 0; });
QUnit.start();

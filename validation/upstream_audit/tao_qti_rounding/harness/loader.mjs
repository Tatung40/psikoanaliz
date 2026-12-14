// Resolve taoQtiItem/* to <SRC>/*.js and extension-less relative imports (no TAO installation needed).
import { pathToFileURL } from 'node:url';
const SRC = process.env.TAO_SRC;
export async function resolve(spec, ctx, next) {
    if (spec.startsWith('taoQtiItem/')) return { url: pathToFileURL(`${SRC}/${spec.slice(11)}.js`).href, shortCircuit: true };
    if (spec === 'lodash') return next(new URL('./node_modules/lodash/lodash.js', import.meta.url).href, ctx);
    return next(spec, ctx);
}

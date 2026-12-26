// Used by the tests: prints what web/gpt.js computes, so Python can compare it with PyTorch.
import { readFileSync } from "node:fs";
import { load } from "../web/gpt.js";

const [modelPath, input] = process.argv.slice(2);
const buf = readFileSync(modelPath);
const gpt = load(buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength));
const { texts, ids } = JSON.parse(input);
let logits;
for (const id of ids) logits = gpt.step(id);
console.log(JSON.stringify({ encoded: texts.map((t) => gpt.tokenizer.encode(t)), logits: Array.from(logits) }));

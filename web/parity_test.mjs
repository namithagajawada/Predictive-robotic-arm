// node web/parity_test.mjs parity.json  -> compares the JS pipeline with the Python demo on a recorded round
import fs from "fs"; import { GRU, Round, rawFeatures } from "./core.js";
const model = JSON.parse(fs.readFileSync(new URL("./model.json", import.meta.url))), d = JSON.parse(fs.readFileSync(process.argv[2]));
const rnd = new Round(new GRU(model)); let maxDiff = 0, commit = null;
d.t.forEach((t, i) => {
  rnd.update(t, rawFeatures(d.lm[i].map(([x, y, z]) => ({ x, y, z }))));
  rnd.probs.forEach((p, k) => { maxDiff = Math.max(maxDiff, Math.abs(p - d.ref[i].probs[k])); }); if (rnd.commit && !commit) commit = rnd.commit.label;
});
console.log("max |JS - Python| prob difference:", maxDiff.toExponential(2), "| JS commit:", commit, "| Python commit:", d.ref.at(-1).commit);
process.exit(maxDiff < 1e-3 && commit === d.ref.at(-1).commit ? 0 : 1);

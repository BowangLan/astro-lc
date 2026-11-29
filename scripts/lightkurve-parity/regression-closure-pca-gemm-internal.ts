/** Test every captured fbpca matrix multiplication with unchanged native operands. */
import { multiplyDenseMatrices } from "../../apps/web/src/lib/numerics/blas/blas-dense-matrix-product";
import { compareExact } from "./exact-comparison";
const folder = ".cache/lightkurve-parity/pca-closure-internal";
const results = [];
for (const file of new Bun.Glob("*.json").scanSync(folder)) {
  const x = await Bun.file(`${folder}/${file}`).json();
  if (!x.stages || !x.matrices) continue;
  for (const [stageIndex, stage] of x.stages.entries())
    for (const [index, op] of stage.operations.entries()) {
      if (op.kind !== "mult") continue;
      const a = x.matrices[op.left.sha256].values,
        b = x.matrices[op.right.sha256].values,
        expected = x.matrices[op.result.sha256].values;
      const result = multiplyDenseMatrices(a, b).flatMap((row) => Array.from(row));
      results.push({
        file,
        stageIndex,
        name: stage.name,
        index,
        left: op.left,
        right: op.right,
        result: op.result,
        shape: [a.length, b.length, b[0].length],
        comparison: compareExact(result, expected.flat()),
      });
    }
  console.log(
    file,
    results.filter((r) => r.file === file).length,
    results.filter((r) => r.file === file && !r.comparison.exact).length,
  );
}
await Bun.write(
  ".cache/lightkurve-parity/regression-closure-pca-gemm/internal-summary.json",
  JSON.stringify({ results }, null, 2) + "\n",
);

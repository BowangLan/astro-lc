/** Independent initial randomized-PCA multiplication controls. No source edits. */
import { gunzipSync } from "node:zlib";
import { createHash } from "node:crypto";
import { Matrix } from "../../apps/web/node_modules/ml-matrix";
import { fusedMultiplyAdd as fma } from "../../apps/web/src/lib/numerics/ieee754/ieee754-arithmetic";
import { multiplyDenseRowMajor } from "../../apps/web/src/lib/numerics/blas/blas-dense-row-major";
import { multiplyDenseColumnMajor } from "../../apps/web/src/lib/numerics/blas/blas-dense-column-major";
import { multiplyDenseMatrices } from "../../apps/web/src/lib/numerics/blas/blas-dense-matrix-product";
import { compareExact } from "./exact-comparison";
const directory = ".cache/lightkurve-parity/regression-closure-pca-gemm";
const manifest = await Bun.file(`${directory}/manifest.json`).json();
const results = [];
function multiply(
  left: number[][],
  right: number[][],
  lanes: number,
  tree: string,
  fused: boolean,
) {
  const rows = left.length,
    inner = right.length,
    width = right[0].length;
  const output = Array.from({ length: rows }, () => new Float64Array(width));
  for (let i = 0; i < rows; i++)
    for (let j = 0; j < width; j++) {
      const sums = new Float64Array(lanes);
      for (let k = 0; k < inner; k++) {
        const lane = k % lanes;
        sums[lane] = fused
          ? fma(left[i][k], right[k][j], sums[lane])
          : sums[lane] + left[i][k] * right[k][j];
      }
      if (tree === "strided") {
        for (let half = lanes / 2; half >= 1; half /= 2)
          for (let lane = 0; lane < half; lane++) sums[lane] += sums[lane + half];
        output[i][j] = sums[0];
      } else if (tree === "adjacent") {
        for (let count = lanes; count > 1; count /= 2)
          for (let lane = 0; lane < count / 2; lane++)
            sums[lane] = sums[lane * 2] + sums[lane * 2 + 1];
        output[i][j] = sums[0];
      } else {
        let sum = 0;
        for (const value of sums) sum += value;
        output[i][j] = sum;
      }
    }
  return output.map((row) => Array.from(row));
}
const flat = (matrix: ArrayLike<number>[]) => matrix.flatMap((row) => Array.from(row));
for (const item of manifest) {
  const bytes = new Uint8Array(await Bun.file(item.path).arrayBuffer());
  if (createHash("sha256").update(bytes).digest("hex") !== item.sha256)
    throw new Error("Stale native trace");
  const x = JSON.parse(gunzipSync(bytes).toString());
  for (const [index, stage] of x.stages.entries()) {
    if (stage.mode !== "randomized") continue;
    const actual = new Matrix(stage.left).mmul(new Matrix(stage.right)).to2DArray();
    const sequential = multiplyDenseMatrices(stage.left, stage.right).map((row) => Array.from(row));
    const candidates = [];
    for (const lanes of [1, 2, 4, 8, 16, 32])
      for (const tree of lanes === 1 ? ["linear"] : ["linear", "strided", "adjacent"])
        for (const fused of [false, true]) {
          const comparison = compareExact(
            flat(multiply(stage.left, stage.right, lanes, tree, fused)),
            stage.product.flat(),
          );
          candidates.push({ lanes, tree, fused, comparison });
        }
    candidates.sort((a, b) => a.comparison.mismatches - b.comparison.mismatches);
    const rows = stage.input.length,
      cols = stage.input[0].length;
    let initial: number[][];
    if (rows >= cols) {
      const centerProjection = multiplyDenseColumnMajor(
        stage.right.map((r: number[]) => Float64Array.from(r)),
        stage.center,
        stage.right[0].length,
      );
      initial = sequential.map((row) => row.map((value, j) => value - centerProjection[j]));
    } else {
      const columns = Array.from({ length: stage.left[0].length }, (_, j) =>
        Float64Array.from(stage.left, (r: number[]) => r[j]),
      );
      const sums = multiplyDenseRowMajor(
        columns,
        new Float64Array(rows).fill(1),
        stage.left.length,
      );
      const centered = sequential.map((row, i) =>
        row.map((value, j) => value - sums[i] * stage.center[j]),
      );
      initial = Array.from({ length: centered[0].length }, (_, j) => centered.map((row) => row[j]));
    }
    results.push({
      sourceId: x.sourceId,
      index,
      name: stage.name,
      inputFlags: stage.inputFlags,
      leftFlags: stage.leftFlags,
      rightFlags: stage.rightFlags,
      mlMatrix: compareExact(flat(actual), stage.product.flat()),
      sequentialFma: compareExact(flat(sequential), stage.product.flat()),
      initialBasisSequentialFmaWithNativeLayoutCentering: compareExact(
        flat(initial),
        stage.initialBasis.flat(),
      ),
      candidates: candidates.slice(0, 10),
    });
    console.log(
      x.sourceId,
      index,
      stage.inputFlags.shape,
      results.at(-1)?.sequentialFma.mismatches,
      results.at(-1)?.initialBasisSequentialFmaWithNativeLayoutCentering.mismatches,
    );
  }
}
await Bun.write(`${directory}/summary.json`, JSON.stringify({ results }, null, 2) + "\n");

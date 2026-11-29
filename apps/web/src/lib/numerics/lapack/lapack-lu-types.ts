/** Library-owned packed LU contract, using LAPACK's zero-based pivot indices. */
export interface LuFactorization {
  /** Unit-diagonal L below the diagonal, and U on/above the diagonal. */
  lu: Float64Array[];
  /** Sequential row swaps: at step i exchange rows i and pivots[i]. */
  pivots: Int32Array;
  /** Zero on success; otherwise the one-based index of the first zero pivot. */
  info: number;
}

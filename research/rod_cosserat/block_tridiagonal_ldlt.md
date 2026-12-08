# Block-tridiagonal LDLT candidate

## Matrix structure

For node-wise generalized coordinates grouped into blocks of size \(b\), the uncoupled local rod energy produces a block-tridiagonal Gauss-Newton matrix under the current adjacent-node element support:

\[
A = \begin{bmatrix}
A_0 & E_0^T \\
E_0 & A_1 & E_1^T \\
& E_1 & A_2 & \ddots \\
&&\ddots&\ddots
\end{bmatrix}.
\]

The C++ candidate stores the diagonal blocks \(A_i\) and lower blocks \(E_i=A_{i+1,i}\). It is independent of the scalar tridiagonal solver used by the fixed-geometry rod-phase subsystem.

## Block LDLT recurrence

The factorization is \(A=LDL^T\), where \(L\) is unit lower block-bidiagonal. For block \(i\),

\[
L_i = E_{i-1}D_{i-1}^{-1},\qquad
D_i = A_i-L_iE_{i-1}^T.
\]

Each diagonal Schur block \(D_i\) is represented by a dense Cholesky factor, allowing solves with \(D_i\) without forming its inverse. The solve consists of block forward substitution, independent dense diagonal solves, and block backward substitution. For fixed block size, work and storage are linear in the number of rod nodes, with a cubic-in-block-size local factorization cost.

## Preconditions and failure behavior

The implementation assumes a symmetric positive-definite block-tridiagonal matrix. It checks diagonal-block symmetry, finite input values, and positive Cholesky pivots of every Schur block. It does not pivot, shift the diagonal, regularize, or silently repair an indefinite matrix. A non-positive Schur pivot is returned as a domain error. The caller must treat failure as a failed solve and retain the previous physical state.

The implementation does not apply to arbitrary indefinite Newton/KKT matrices, contact-induced nonlocal couplings, or block bandwidth greater than one. Those cases require a wider banded or general sparse solver and a separate analysis of symmetry and definiteness.

## Validation gates

The C++ tests construct known SPD block-tridiagonal systems by forming \(A=LDL^T\), solve with block sizes 2 and 6, compare against known solutions, and recompute the true relative residual from the original block matrix. Failure tests cover invalid dimensions, non-finite input, nonsymmetric diagonal blocks, non-positive initial pivots, and non-positive Schur complements.

Passing these tests validates the kernel on the tested systems. It does not establish end-to-end speedup, robustness for badly conditioned physical systems, or correctness of the Cosserat matrix assembly. The next step is to feed small dense Gauss-Newton matrices from the Python reference into this solver and compare factorization/solve residuals with a dense reference before benchmarking.

# Theory: what is proved, what is cited, what is only measured

Notation. A layer has weights `W` (rows = output channels), per-row scales `s > 0` fixed in advance, integer codes
`Z` in a box `[lo, hi]`, quantized weights `W_q = diag(s) Z`. Calibration inputs `x_1..x_N`, float network `f`,
quantized network `f_q`. The objective of the method is the output squared error

    L(Z) = (1/N) sum_n || f_q(x_n) - f(x_n) ||^2 .

## 1. The quadratic model (cited approximation)
For a change `E = diag(s) D` of one layer (`D` integer),

    L(W + E) ≈ L + <g, E> + tr(G E H E^T),

with `g` the exact gradient of `L` at the current quantized weights (back-propagation), `H` the second moment of
the layer input, and `G` the output-side Gauss-Newton factor. `2 (G ⊗ H)` is the Kronecker-factored (K-FAC)
approximation of the Gauss-Newton matrix (Martens and Grosse, ICML 2015; for convolutions Grosse and Martens,
ICML 2016; expand and reduce variants: Eschenhagen et al., NeurIPS 2023). `G` is estimated without a Jacobian:
for `v ~ N(0, I)`, `E[(J^T v)(J^T v)^T] = J^T J`. **Not proved here, measured:** `scripts/diag_curvature.py`
compares `tr(G E H E^T)` with the exact `||J E||^2 / N` (forward-mode products) layer by layer
(`results/checks/diag_curvature_taesd_W3.txt`, `results/checks/diag_curvature_resnet8_W3.txt`, `results/checks/diag_solver_moves_resnet8_W3.txt`).

## 2. The integer step never increases the model (proved)
`src/kround/descent.py` minimizes `m(D) = <g, E> + c tr(G E H E^T)`, `c > 0`, by one-coordinate moves.

**Claim.** Every accepted move lowers `m`, and the codes stay in the box.
**Proof.** Fix all entries but `(j, k)` and move it by an integer `t`. With `r = ∇_E m` at the current point,
the change is `Δm(t) = r_jk s_j t + c G_jj H_kk s_j^2 t^2`, a convex parabola in `t` when `G_jj, H_kk > 0`
(they are diagonal entries of positive semidefinite matrices; entries with zero curvature are skipped). The code
takes the integer nearest to the real minimizer, clipped to the box; the move is made only if `Δm(t) < 0`.
After the move `r` is updated exactly: `r ← r + 2 c s_j t G[:, j] H[k, :]` (the derivative of the quadratic term).
So `m` decreases strictly at every move, and since the box is finite, a sweep without a cap would stop after finitely
many moves. ∎ Two caveats: the code stops after a fixed number of sweeps (30 per step), possibly before no single move
can lower `m`; and coordinates with `G_jj = 0` or `H_kk = 0` (no curvature, so a linear model) are skipped. (Tested against brute force: `tests/test_descent.py`.)

## 3. The calibration loss never increases (proved, by construction)
`src/kround/kgn.py` keeps a step only if the measured `L` on the fitting images is lower than before and the loss on
the held-back images is not higher; otherwise it restores the previous codes and raises `c`.
**Claim.** The sequence of fitting losses of accepted states is strictly decreasing and the algorithm stops.
**Proof.** Acceptance requires a strict decrease of a measured quantity, rejected steps leave the state unchanged,
and the number of trials per layer and sweep is bounded. ∎ Nothing is claimed about convergence to a global
minimum: the problem is an integer least-squares problem, NP-hard in general.

## 4. Damping (cited rule)
`c` follows the Levenberg-Marquardt rule on `ρ = (actual decrease) / (predicted decrease)`: halve after `ρ > 0.75`,
double after `ρ < 0.25`, multiply by four after a rejected step (Nocedal and Wright, *Numerical Optimization*,
2nd ed., ch. 4 and 10). As implemented, the predicted decrease is that of the undamped model (`c = 1`), and `c` may
fall to 1e-3; with `c < 1` the predicted decrease can be small or negative and `ρ` is then not meaningful. Safety
does not depend on it: a step is kept only if the measured loss falls (section 3).

## 5. Why layer-by-layer steps (measured, explained)
With all layers stepping at once, the block-diagonal model ignores the coupling between layers: each layer's step
alone targets the whole output error, so together they overshoot. On the decoder, per-layer K-FAC is close to the
exact term (ratio exact/model 0.54 to 1.47 on all 35 layers, `results/checks/diag_curvature_taesd_W3.txt`), yet joint steps needed `c` near 100; layer-by-layer steps with a fresh
gradient (block Gauss-Seidel) reached a lower loss (development data).

## 6. Why expand beats reduce on ResNet-8 (measured, explained)
On random code changes (`results/checks/diag_solver_moves_resnet8_W3.txt`, last column), the ratio exact/model is
1.0 to 1.6 for K-FAC-reduce and 1.0 (the final linear layer) to 17.8 for expand. On the changes the solver actually
chooses, reduce underestimates 228 to 375 times on the main convolutions of s1 to s3 (9 and 29 times on the two skip
convolutions) and expand 35 to 100 times on all of them; the stem and the linear layer are closer. A second set of random changes (`results/checks/diag_curvature_resnet8_W3.txt`) gives exact/model 1.0 to 13.5 for
expand and 0.95 to 1.8 for reduce. The solver seeks directions of low model curvature; averaging inputs over positions (reduce) hides spatially
varying directions, which the solver then picks. Average accuracy of a curvature model on random directions is
therefore the wrong test for an optimizer.

## 7. Exact patch objective for AdaRound/BRECQ on large feature maps (proved)
A unit (one 3x3 layer, or a block of three) changes no resolution; its output at a pixel depends only on inputs within
its radius `r` (1 for a layer, 3 for a block). For a window of size `c + 2r` lying inside the picture, the unit's
output on the central `c x c` interior equals the full-picture output there, because every value it depends on is
inside the window and the window's own zero padding only affects pixels within `r` of its edge. ∎ Windows are kept
inside the picture, so output pixels within `r` of the picture edge are never in the loss, and pixels near the center
are sampled more often: the objective is exact per patch, not an equal weighting of the whole map. NWQ is trained on
8x8 latent crops decoded without trimming: its loss is an approximation of the full-picture loss.
(Tested on every decoder unit: `tests/test_baselines.py::test_crop_interior_is_exact_for_decoder_units`.)

## 8. Packed files reload exactly (tested)
`src/kround/pack.py` stores b-bit codes as bit planes with float32 scales; scales are rounded to float32 when they
are made, so `codes × scale` is the same in memory and after reloading (`tests/test_pack.py`).

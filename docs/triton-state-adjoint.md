# Eliminating a recurrent state tape in Triton

The [`ReduceStateAdjoint` pattern](../src/enzyme_ad/jax/Passes/ReduceStateAdjoint.cpp)
runs in `enzyme-triton-opt` after combined reverse differentiation. It eliminates
a matrix saved at every step when the reverse sweep uses that matrix for a
movable gradient and a scaled sum of products. It leaves the matrix adjoint
itself in the reverse loop.

## A worked example

Consider one program with a state `H[K, V]`. All values below are FP32.
At step `t`, `q`, `k` and `g` have length `K`, and `v`, `o` and `do` have
length `V`. The code omits addresses, masks and an optional scale on `q`.

```python
# Original forward sweep
for t in range(T):
    tape[t] = H
    a = tl.exp(g[t])[:, None]
    H = a * H + k[t][:, None] * v[t][None, :]
    o[t] = tl.sum(q[t][:, None] * H, axis=0)

# Original reverse sweep
dH = dH_final
for t in reversed(range(T)):
    x = tape[t]
    a = tl.exp(g[t])[:, None]
    y = a * x + k[t][:, None] * v[t][None, :]
    seed = do[t]
    do[t] = 0
    dq[t] = tl.sum(y * seed[None, :], axis=1)
    D = dH + q[t][:, None] * seed[None, :]
    dk[t] = tl.sum(D * v[t][None, :], axis=1)
    dv[t] = tl.sum(D * k[t][:, None], axis=0)
    dg[t] = tl.exp(g[t]) * tl.sum(x * D, axis=1)
    dH = a * D
```

The output gradient is available in a combined pullback. The forward sweep
can compute `dq` while `H` is live. The remaining use of `x` is in `dg`.
For that use, carry a vector `p[K]` across reverse iterations.

```python
# Transformed forward sweep
for t in range(T):
    a = tl.exp(g[t])[:, None]
    H = a * H + k[t][:, None] * v[t][None, :]
    o[t] = tl.sum(q[t][:, None] * H, axis=0)
    dq[t] = tl.sum(H * do[t][None, :], axis=1)

tl.debug_barrier()
dH = dH_final
p = tl.sum(H * dH_final, axis=1)  # Folded to zero for a zero terminal seed
for t in reversed(range(T)):
    seed = do[t]
    do[t] = 0
    D = dH + q[t][:, None] * seed[None, :]
    dk_local = tl.sum(D * v[t][None, :], axis=1)
    dk[t] = dk_local
    dv[t] = tl.sum(D * k[t][:, None], axis=0)
    p = p + (q[t] * dq[t] - k[t] * dk_local)
    dg[t] = p
    dH = tl.exp(g[t])[:, None] * D
```

The code reloads the local `dq` just written and uses the SSA value of
`dk_local` before any accumulation into its destination. Existing output
stores, seed clears, masks, barriers and any other gradient contributions
remain in the kernel. For a scalar gate, sum the vector difference over the
remaining axis before updating a scalar `p`. Swapping the two matrix axes
works as well.

## Why this works

Write `X` and `Y` for the state entering and leaving a step. Let `d` be the
adjoint arriving from later steps and `U` the local adjoint of the updated
state. Let `R` sum over the axes on which the scale `A` was broadcast.

```text
Y = A * X + B       B = outer(k, v)
D = d + U           U = outer(q, do)
d_prev = A * D
```

For `A = exp(g)`, the contribution to `dg` from this transition is
`A * R(X * D)`. Start each reverse step with `p = R(Y * d)`. Then

```text
dg = R(X * d_prev)
   = R((Y - B) * D)
   = p + R(Y * U) - R(B * D)
   = p + q * dq - k * dk_local
```

The last equality uses the two existing row sums. The first equality says
the resulting `dg` is exactly the carry required by the next step.
There is no division by the gate. If `q` is multiplied by a common scale,
the matching `dq` already includes that scale and the product uses the
original unscaled `q`.

At `T = 1024`, a 64 by 64 FP32 tape costs 16 MiB per program, or 1 GiB for
64 programs. Here the extra loop carry is 64 FP32 values for a row gate
or one for a scalar gate. It has no time dimension. The forward state and
reverse state adjoint still each occupy a matrix while live. Reading the
seed twice and reloading `dq` trade vector traffic for the state tape.

## When the gate scales columns

The value gate in Gated Slot Attention uses `A[1, V]`. Now `R` reduces
the key dimension. Factoring the same two terms gives

```text
R(Y * U) = do * sum(Y * q[:, None], axis=0) = do * o
R(B * D) = v  * sum(D * k[:, None], axis=0) = v  * dv_local
p_next   = p + (do * o - v * dv_local)
```

The pass moves `dq` as before to remove the other use of the state.
Here it reloads the forward output `o` using the matching iteration.
It requires an unrounded FP32 result, a single injective store into a
disjoint allocation and the same active lanes as the zero-padded seed.
An output overwritten by another program cannot supply this term.

## Matching and safety

- Start at a rank-two FP32 state in a one-dimensional tape. Require one
  write of a loop argument and one reverse read of the complementary slot
  in paired, unit-step loops. The two uses must reconstruct the updated
  state and compute the scaled reduction.
- Compare the replay with the forward yield, including immutable input
  addresses, padding, masks and operations. Match the same scale in the
  state transition, the adjoint transition and the scaled sum. Follow the
  actual broadcast and reduction axes. Kernel names play no role.
- Require the existing contractions, a movable gradient store and proof
  of an exclusive writer for each active address across the launch.
  The caller supplies the existing gradient-grid and pointer contracts.
  An accumulating or shared `dq` cannot provide a local contribution.
  Masked reloads must contribute zero in inactive lanes.
- Check that moving the seed load before the reverse loop is safe. Keep
  any consuming store at its original position. Synchronize within the
  program before rereading the moved gradient or consuming the seed.
  Coverage of a zero-initialized destination is proved before the move.
- The identity holds in real arithmetic. The pattern requires reassociation
  on the participating adjoint arithmetic. FP32 summation order changes
  and a long scan can accumulate rounding error. The original FP32
  gradient store retains its flush-to-zero handling. Bitwise agreement
  of the gate gradient is not guaranteed.

The rule requires a read of the **updated** state. Reading the incoming
state instead changes the recurrence. A state-dependent update, a general
matrix product in place of the outer product, another user of the taped
matrix, or a reduction that uses the wrong axis also prevents the rewrite.

The [MLIR test](../test/lit_tests/diffrules/triton/triton_reduce_state_adjoint.mlir)
starts from forward Triton IR and differentiates it. It checks both terminal
conditions, the shape of the carry, seed consumption, coverage and both
gate orientations. It also checks that a shared or accumulating query
gradient or a possible alias of the output prevents the rewrite.

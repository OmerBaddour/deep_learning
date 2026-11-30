# Task 3 — Design the tensor engine (paper, no code)

**Prereq:** `general.md`; ideally task 1 done so the motivation has numbers.
**Goal:** answer *what does the library look like when a graph node holds an array
instead of a scalar?* Design only — no fast code yet.

Key design questions:
- **What is the new node?** A `Tensor` with `data` (an ndarray-shaped buffer), `grad`
  (same shape), an `op`, and `children` — the same autograd skeleton `Value` already
  has, just vectorized. The `forward`/`backward` topo-sort logic transfers almost
  unchanged; only the per-op math becomes array math.
- **What are the ops now?** Not scalar `+`/`*`. They become `MatMul`, `Add` (broadcast
  bias), `Tanh`/`ReLU` (elementwise), and a loss op. Derive each backward on paper:
  - `Y = X @ W`: `dX = dY @ Wᵀ`, `dW = Xᵀ @ dY`.
  - `Y = X + b` (broadcast): `db = sum(dY, axis=0)`.
  - elementwise `f`: `dX = dY * f'(X)`.
- **Batching — the big structural change.** Process a whole batch as rows of a matrix
  `X` (shape `[batch, in]`). Note how this differs from today's single fixed graph
  with mutated leaves: instead of re-walking a scalar graph per image, one matmul
  handles the batch. This is where ~10⁵ scalar ops collapse to a handful of tensor ops.
- **Mapping onto existing classes.** A `Layer` becomes one `MatMul` + one `Add` + one
  activation on tensors, regardless of neuron count. Sketch how `Neuron`/`Layer`/`MLP`
  translate (or dissolve).
- **What stays identical?** The engine's *shape*: topological sort + reverse-mode
  accumulation with `+=`. Reassuring — you're not relearning backprop, just changing
  the element type from scalar to array.

**Deliverable:** `3_tensor_engine_design.md` (writeup) — the `Tensor` class sketch,
the op set with per-op forward/backward math, the batching scheme, and a before/after
diagram of the collapsed graph.

## Session kickoff prompt
> "Read `data/omer_questions/simd_speedup_plan/general.md` and `3_tensor_engine_design.md`,
> plus my current `value.py`/`op.py`/`layer.py`/`multi_layer_perceptron.py`. Help me
> design the tensor-based engine: the `Tensor` node, the op set
> (MatMul/Add/activation/loss), each op's backward math, batching, and how it maps
> onto my existing classes. Output the design writeup. Don't implement yet."

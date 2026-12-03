# XOR-closed QAOA

**Memory-efficient CPU and CUDA state-vector simulation of the Quantum Approximate Optimization Algorithm for weighted Max-Cut.**

This research project explores how the algebraic structure of QAOA can be exploited to reduce global-memory traffic, accelerate Hamiltonian construction, and efficiently compute variational gradients. The central idea is to partition the state vector into independent XOR-closed groups of amplitudes, allowing multiple mixer operations to be performed locally rather than repeatedly traversing the entire state vector.

The repository contains CPU reference implementations, optimized GPU kernels, finite-difference and adjoint gradient implementations, benchmark notebooks, and mathematical derivations in English and Russian.

## 1. Mathematical formulation

Consider a weighted undirected graph with $N$ vertices and a symmetric weight matrix $W$. The Max-Cut objective is

$$
C(x)=\sum_{i\lt j}W_{ij}(x_i\oplus x_j),\qquad x\in\lbrace 0,1\rbrace^N.
$$

Using the minimization convention $H_C=-C$, the QAOA state at depth $p$ is

$$
|\psi(\boldsymbol\gamma,\boldsymbol\beta)\rangle=U_M(\beta_p)U_C(\gamma_p)\cdots U_M(\beta_1)U_C(\gamma_1)|+\rangle^{\otimes N},
$$

where

$$
U_C(\gamma)=e^{-i\gamma H_C},\qquad U_M(\beta)=e^{-i\beta H_M},\qquad H_M=\sum_{k=0}^{N-1}X_k.
$$

The variational objective is the expectation value $F(\boldsymbol\gamma,\boldsymbol\beta)=\langle\psi|H_C|\psi\rangle$.

### 1.1. Exact symmetry reduction

Weighted Max-Cut is invariant under global bit inversion: $C(x)=C(\bar x)$. Both the cost and mixer Hamiltonians commute with the global bit-flip operator $X^{\otimes N}$, and the initial state belongs to its positive symmetry sector.

Consequently, complementary computational-basis states have equal amplitudes throughout the QAOA evolution. Keeping only representatives with the most significant bit fixed to zero reduces the number of stored amplitudes from $2^N$ to $2^{N-1}$ without approximating the quantum dynamics.

In the reduced index space, the original $N$ Pauli-X operations correspond to the XOR masks

$$
m_k=2^k,\quad k=0,\ldots,N-2,\qquad m_{N-1}=2^{N-1}-1.
$$

The final mask accounts for flipping the fixed bit and mapping the resulting bit string back to its representative.

### 1.2. XOR-closed mixer

The action of an individual mixer term is a pairwise rotation of amplitudes:

$$
\psi'_j=\cos(\beta)\psi_j-i\sin(\beta)\psi_{j\oplus m_k}.
$$

For a selected group $A$ of mixer masks, define their XOR closure as the binary linear subspace

$$
V_A=\mathrm{span}_{\mathbb F_2}\lbrace m_k:k\in A\rbrace.
$$

If the rank of the selected masks is $r$, the closure contains $2^r$ indices. Its cosets

$$
C_j^{(A)}=j\oplus V_A
$$

partition the state-vector index space into $2^{N-1-r}$ independent groups. Every mixer operation in $A$ maps each group onto itself.

For example, the masks `001` and `010` generate the closure `{000, 001, 010, 011}`. On a three-bit reduced index space, the corresponding independent amplitude groups are:

```text
Group 0: 000  001  010  011
Group 1: 100  101  110  111
```

Both mixer operations can be applied independently within each group. This allows a GPU kernel to load a tile of amplitudes, perform several mixer rotations using registers, warp shuffles and shared memory, and write the result back to global memory only once.

Because all Pauli-X mixer terms commute, their execution order can also be rearranged. Alternating the order of mixer groups between consecutive QAOA layers enables fusion of a mixer group, the subsequent diagonal phase operation, and the same mixer group in the next layer.

For an ideal fused schedule with $G$ mixer groups and $p$ layers, the number of full state-vector passes is $p(G-1)+1$, compared with $p(N+1)$ for an unfused implementation with one pass per Pauli-X term and cost layer. This is a theoretical memory-traffic comparison, not a measured runtime speedup.

## 2. Hamiltonian construction

The cost Hamiltonian is diagonal in the computational basis. Instead of constructing a dense matrix or independently evaluating every cut, the project investigates recursive energy construction.

For an index $j$ whose bit $k$ is zero, define $s_i(j)=1-2x_i(j)$. Flipping bit $k$ changes the cut by

$$
C(j\oplus 2^k)-C(j)=\sum_{i=0}^{N-1}W_{ki}s_i(j).
$$

The energies of newly generated states are obtained from previously computed energies using this local correction. The implemented minimization Hamiltonian uses the opposite sign.

The investigated approaches include recursive doubling, local correction updates in Gray-code order, and parallel local updates on the GPU. In the parallel scheme, logical workers own disjoint sets of indices and update their energies independently, avoiding the need to materialize a full intermediate correction vector.

For dense graphs, the theoretical arithmetic complexity of the sequential local-update method is $O(N^2+2^{N-1})$. With $2^q$ logical workers, the parallel local-update method has work complexity $O(N^2 2^q+2^{N-1})$, reflecting the trade-off between independent initialization and parallelism. Both retain an exponentially sized diagonal energy array.

See the [Hamiltonian construction documentation](docs/Hamiltonian_construction_en.md) for derivations, complexity estimates and implementation details.

## 3. Variational optimization and gradients

Two GPU optimization approaches are provided, both based on the Adam optimizer.

| Method | Principle |
| --- | --- |
| Finite differences | Estimate derivatives by perturbing variational parameters and reevaluating the objective. |
| Adjoint differentiation | Compute all parameter derivatives through a forward evolution followed by a reverse sweep. |

For a unitary operation $U(\theta)=e^{-i\theta H}$, let $\psi$ and $\lambda$ denote the forward and adjoint states immediately after that operation. In the normalized-state convention, its gradient contribution is

$$
\frac{\partial F}{\partial\theta}=2\mathrm{Im}\langle\lambda|H|\psi\rangle.
$$

The adjoint is initialized at the final state as $|\lambda\rangle=H_C|\psi\rangle$. During the reverse sweep, both states are propagated through the inverse unitary operations.

The diagonal cost operator makes the gamma-gradient contribution elementwise. The mixer gradient uses the same XOR partners as the forward mixer. Therefore, gradient accumulation and inverse evolution can be fused within local amplitude groups, reusing data that is already available in fast GPU memory.

Unlike finite differences, adjoint differentiation does not require independent circuit evaluations for every variational parameter. For fixed graph size, its evolution workload scales linearly with circuit depth rather than quadratically. The derivative is analytic; numerical results remain subject to floating-point precision.

See the [adjoint gradient documentation](docs/Adjoint_gradient_en.md) for the full derivation.

## 4. Repository structure

```text
XOR-closed-QAOA/
├── docs/
│   ├── Hamiltonian_construction_en.md
│   ├── Hamiltonian_construction_ru.md
│   ├── Mixer_XOR_closure_en.md
│   ├── Mixer_XOR_closure_ru.md
│   ├── Adjoint_gradient_en.md
│   └── Adjoint_gradient_ru.md
├── notebooks/
│   ├── QAOA_forward_benchmark.ipynb
│   ├── QAOA_forward_benchmark.csv
│   ├── hamiltonian_benchmark.ipynb
│   ├── double_local_P_benchmark.ipynb
│   └── local_P_benchmark.ipynb
├── src/
│   ├── QAOA_forward_cpu_slow.py
│   ├── QAOA_forward_cpu_fast.py
│   ├── QAOA_forward_gpu.py
│   ├── QAOA_GPU_FD.py
│   ├── QAOA_GPU_adjoint.py
│   ├── hamiltonian_construction_cpu.py
│   └── hamiltonian_construction_gpu.py
└── README.md
```

| Source module | Purpose |
| --- | --- |
| [`QAOA_forward_cpu_slow.py`](src/QAOA_forward_cpu_slow.py) | CPU baseline for forward state-vector evolution. |
| [`QAOA_forward_cpu_fast.py`](src/QAOA_forward_cpu_fast.py) | Optimized CPU forward evolution. |
| [`QAOA_forward_gpu.py`](src/QAOA_forward_gpu.py) | CUDA forward evolution using XOR-closed amplitude tiles. |
| [`QAOA_GPU_FD.py`](src/QAOA_GPU_FD.py) | GPU QAOA optimization with finite-difference gradients and Adam. |
| [`QAOA_GPU_adjoint.py`](src/QAOA_GPU_adjoint.py) | GPU QAOA optimization with adjoint gradients and Adam. |
| [`hamiltonian_construction_cpu.py`](src/hamiltonian_construction_cpu.py) | CPU algorithms for constructing the diagonal cost Hamiltonian. |
| [`hamiltonian_construction_gpu.py`](src/hamiltonian_construction_gpu.py) | GPU algorithms for parallel Hamiltonian construction. |

## 5. Getting started

Clone the repository:

```bash
git clone https://github.com/HarshkouAp/XOR-closed-QAOA.git
cd XOR-closed-QAOA
```

Create a Python virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Or on Linux/macOS:

```bash
source .venv/bin/activate
```

Install the common scientific Python and notebook dependencies:

```bash
python -m pip install numpy scipy networkx numba matplotlib jupyterlab
```

GPU execution additionally requires an NVIDIA GPU, a compatible driver and a CuPy distribution matching the supported CUDA environment. Follow the [CuPy installation guide](https://docs.cupy.dev/en/stable/install.html) to select the appropriate package; do not install multiple competing CuPy distributions in the same environment.

The commands above are a starting environment rather than a pinned, tested dependency lockfile.

### Forward simulation example

The following example illustrates the GPU forward interface. Run it from the repository root in an environment with the GPU dependencies installed.

```python
import numpy as np
import networkx as nx
from src.QAOA_forward_gpu import QAOA

N = 16
p = 2

graph = nx.gnp_random_graph(N, 0.6, seed=42)
for u, v in graph.edges:
    graph[u][v]["weight"] = 1.0

# Parameters: [gamma_1, ..., gamma_p, beta_1, ..., beta_p]
angles = np.array([0.3, 0.5, 0.7, 0.4], dtype=np.float32)

solver = QAOA(graph)
state, elapsed = solver.forward(angles)

# Normalize probabilities independently of the stored amplitude convention.
probabilities = np.abs(state) ** 2
probabilities /= probabilities.sum()

print(f"Stored amplitudes: {state.size}")
print(f"Forward evolution: {elapsed:.6f} s")
print(f"Most probable representative: {np.argmax(probabilities):0{N}b}")
```

The returned state contains one representative per complementary pair. The normalized probability array above describes the distribution over these pairs, not the probability of each individual full-space bit string. The GPU forward timing measures evolution, excluding Hamiltonian and mixer setup, initial-state allocation and the final device-to-host state transfer.

## 6. Benchmarks and reproducibility

Launch JupyterLab from the repository root:

```bash
python -m jupyterlab
```

| Notebook / data | Experiment |
| --- | --- |
| [QAOA forward benchmark](notebooks/QAOA_forward_benchmark.ipynb) | Comparison of baseline CPU, optimized CPU and GPU forward evolution. |
| [Forward benchmark data](notebooks/QAOA_forward_benchmark.csv) | Recorded forward-evolution timings in seconds. |
| [Hamiltonian benchmark](notebooks/hamiltonian_benchmark.ipynb) | Comparison of cost-Hamiltonian construction methods. |
| [Double local P benchmark](notebooks/double_local_P_benchmark.ipynb) | Benchmark of double/local-update construction methods. |
| [Local P benchmark](notebooks/local_P_benchmark.ipynb) | Investigation of the parallel local-update parameter and execution time. |

The benchmark notebooks are the entry point for reproducing performance measurements. Compare timings at matched graph size, density, circuit depth and precision. Separate one-time preparation and kernel compilation from repeated execution when measuring steady-state performance.

Actual runtime and memory throughput depend on hardware, CUDA configuration, tile geometry, register pressure and floating-point precision. The algorithms preserve the underlying QAOA evolution mathematically, but state-vector simulation still requires exponential memory and computation. No polynomial-time classical simulation or approximation guarantee for Max-Cut is claimed.

## 7. Mathematical documentation

| Topic | English | Russian |
| --- | --- | --- |
| Recursive Hamiltonian construction and local updates | [EN](docs/Hamiltonian_construction_en.md) | [RU](docs/Hamiltonian_construction_ru.md) |
| XOR closure, independent amplitude groups and GPU mixer | [EN](docs/Mixer_XOR_closure_en.md) | [RU](docs/Mixer_XOR_closure_ru.md) |
| Adjoint differentiation and fused gradient computation | [EN](docs/Adjoint_gradient_en.md) | [RU](docs/Adjoint_gradient_ru.md) |

## 8. Research scope

This repository is a research implementation of classical QAOA simulation for weighted Max-Cut. Its primary focus is computational efficiency through exact symmetry reduction, locality-aware mixer execution, recursive Hamiltonian construction and adjoint differentiation. It is not a general-purpose quantum circuit simulator or a quantum-hardware execution framework.

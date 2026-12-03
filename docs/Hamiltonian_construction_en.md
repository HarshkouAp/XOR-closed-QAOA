# 1. Efficient Hamiltonian Construction

## 1.1. Problem Formulation

Consider a weighted undirected graph $G=(V,\mathcal{E})$ with $N\geq 1$ vertices numbered from $0$ to $N-1$. Its weighted adjacency matrix $W$ satisfies the conditions

$$
W\in\mathbb{R}^{N\times N},\qquad W=W^T,\qquad W_{ii}=0.
$$

Here, $W_{ij}$ is the weight of the edge between vertices $i$ and $j$, with $W_{ij}=0$ if the edge is absent. In the Max-Cut problem, each configuration defines a partition of the vertices into two sets. We encode the configuration using binary variables $x_i\in\{0,1\}$: vertex $i$ belongs to the set labeled $x_i$.

We use the integer $x$ as the index of the computational basis state $|x\rangle=|x_{N-1}\ldots x_0\rangle$. The bits $x_i$ and their corresponding spin variables $s_i(x)$ are defined by

$$
x=\sum_{i=0}^{N-1}2^i x_i,\qquad s_i(x)=(-1)^{x_i}=1-2x_i.
$$

Thus, $x$ is the integer state index, $x_i$ is the value of its $i$-th bit, and $s(x)=(s_0(x),\ldots,s_{N-1}(x))^T\in\{-1,+1\}^N$ is the spin vector of the same configuration. The binary and spin representations define the same graph cut.

The cost Hamiltonian of the Max-Cut problem is given by

$$
H_C=\frac12\sum_{0\leq i\lt j\lt N}W_{ij}(I-Z_iZ_j),
$$

where $Z_i$ is the Pauli $Z$ operator acting on qubit $i$ and as the identity on all other qubits. Since $Z_i|x\rangle=s_i(x)|x\rangle$, every computational basis state is an eigenstate of $H_C$:

$$
H_C|x\rangle=E(x)|x\rangle.
$$

The eigenvalue $E(x)\in\mathbb{R}$ is the **scalar energy of a particular configuration**. It equals the total weight of the edges crossing the corresponding cut:

$$
E(x)=\frac12\sum_{0\leq i\lt j\lt N}W_{ij}[1-s_i(x)s_j(x)].
$$

Given the symmetry and zero diagonal of the matrix $W$, the same scalar energy can be expressed in terms of a quadratic form:

$$
E(x)=\frac14\left[\sum_{i,k=0}^{N-1}W_{ik}-s(x)^TWs(x)\right]=\frac14\sum_{i,k=0}^{N-1}W_{ik}[1-s_i(x)s_k(x)].
$$

The full Hamiltonian is diagonal; therefore, it can be stored as a real-valued vector $\mathbf{E}=(E(0),\ldots,E(2^N-1))^T$ rather than a dense matrix. 

To compute all energies simultaneously, we introduce the spin configuration matrix $S\in\{-1,+1\}^{2^N\times N}$, whose rows correspond to computational basis states and whose columns correspond to graph vertices:

$$
S_{ji}=s_i(j)=1-2\left(\left\lfloor\frac{j}{2^i}\right\rfloor\bmod 2\right),\qquad j=0,\ldots,2^N-1,\quad i=0,\ldots,N-1.
$$

Here, the index $j$ denotes the integer state index (previously denoted by $x$), while $i$ and $k$ are spin indices. The tensor contraction defining the entire vector of diagonal elements of the Hamiltonian is then given by

$$
\boxed{\mathbf{E}_j=\frac14 \bigg( \sum_{i,k=0}^{N-1}W_{ik}- S_{ji}W_{ik}S_{jk}\bigg).}
$$

In this expression, $j$ is the free index defining the output vector, while $i$ and $k$ are contraction indices. In terms of `np.einsum`, this contraction has the signature `ji,ik,jk->j`.


## 1.2. Global Spin-Flip Symmetry

The Max-Cut problem exhibits global $\mathbb{Z}_2$ symmetry: simultaneously flipping all spins leaves the cut value unchanged, since the energy depends only on pairwise spin products:

$$
E(x)=E(\bar{x}),\qquad \bar{x}=(2^N-1)\oplus x,
$$

where $\oplus$ denotes the bitwise XOR operation and $\bar{x}$ is the complementary bit string.

Thus, it is sufficient to compute and store only half of the energy vector by fixing the most significant bit $x_{N-1}=0$. Hamiltonian construction then reduces to computing the vector:

$$
\boxed{\mathbf{E}=(E(0),\ldots,E(2^{N-1}-1))^T\in\mathbb{R}^{2^{N-1}}.}
$$

The computational complexity of constructing the energy vector through tensor contraction is $O(N^2 2^{N-1})$, while the space complexity when explicitly storing the spin configuration matrix is $O(N2^{N-1})$.

## 1.3. Tensor Representation of the Energy Correction

Constructing the energy vector through tensor contraction involves a large number of redundant computations. This is because the energy of each configuration is computed independently, even though the energies of nearby configurations share many identical terms.

Consider two states with indices $j$ and $j'$ whose Hamming distance is one. These states differ only in the value of a single bit $k$:

$$
j'=j\oplus m_k,\qquad m_k=2^k.
$$

The quadratic contraction defining the energy of each state contains $N^2$ terms. However, flipping a single spin changes only the terms corresponding to edges incident to vertex $k$. For a dense graph, there are at most $N-1$ independent terms of this kind. Therefore, rather than recomputing the energy, it is sufficient to compute its change.

Let $S\in\{-1,+1\}^{2^{N-1}\times N}$ denote the spin configuration matrix of the reduced space. When bit $k$ is flipped, the corresponding spin changes sign, while all other spins remain unchanged:

$$
S_{j'i}=S_{ji}(1-2\delta_{ik}),
$$

where $\delta_{ik}$ is the Kronecker delta.

Define the energy correction associated with flipping bit $k$:

$$
\Delta_k(j)=E(j\oplus m_k)-E(j).
$$

Using the tensor representation of the energy from Section 1.1, we obtain

$$
\Delta_k(j)=\frac14(S_{ji}W_{il}S_{jl}-S_{j'i}W_{il}S_{j'l}).
$$

Substituting the expression for the spin transformation, we obtain

$$
\Delta_k(j)=\frac14 S_{ji}W_{il}S_{jl}[1-(1-2\delta_{ik})(1-2\delta_{lk})].
$$

Expanding the brackets yields

$$
\Delta_k(j)=\frac12 S_{ji}W_{il}S_{jl}(\delta_{ik}+\delta_{lk}-2\delta_{ik}\delta_{lk}).
$$

Given the symmetry of the adjacency matrix $W_{ik}=W_{ki}$ and its zero diagonal elements $W_{kk}=0$, the expression simplifies to

$$
\boxed{\Delta_k(j)=S_{jk}W_{ki}S_{ji}.}
$$

Thus, the energy of the state obtained by flipping a single bit is given by

$$
\boxed{E(j\oplus m_k)=E(j)+S_{jk}W_{ki}S_{ji}.}
$$

In the resulting expression, contraction is performed only over index $i$. Consequently, computing the energy of a neighboring state requires $O(N)$ operations instead of $O(N^2)$.

We generalize the resulting expression to all states and all possible flips of the free bits. To this end, we introduce the correction tensor $Q\in\mathbb{R}^{2^{N-1}\times(N-1)}$:

$$
\boxed{Q_{jk}=S_{jk}W_{ki}S_{ji}.}
$$

The element $Q_{jk}$ specifies the change in energy of the state with index $j$ when bit $k$ is flipped. Indices $j$ and $k$ are free, while contraction is performed over index $i$.

Enumerating configurations sequentially so that each successive state differs from the preceding one by exactly one bit reduces the computational complexity of constructing the energy vector to

$$
O(N2^{N-1}).
$$

## 1.4. Recursive Construction of the Energy Vector

To reduce the computational complexity further, we need to choose an order of Hamiltonian construction that allows us to reuse not only the computed energies but also the corrections themselves. Since corrections for states that are close in Hamming distance share many identical terms, it is advantageous to compute them in groups corresponding to flips of the same bit.

To this end, we construct the energy vector by successively doubling the set of configurations under consideration.

At stage $k$, define the index set $V_k=\{0,\ldots,2^k-1\}$. In each configuration belonging to this set, the $k$ least significant bits are free, while all higher-order bits are zero. Starting from $V_0=\{0\}$, we double the set by setting bit $k$ to one:

$$
V_{k+1}=V_k\sqcup(m_k\oplus V_k),\qquad m_k\oplus V_k=\{j\oplus m_k:j\in V_k\}.
$$

The sets are disjoint: bit $k$ is zero in the first set and one in the second. For $j\in V_k$, we have $j\oplus m_k=j+2^k$.

Let $\mathbf{E}^{(k)}\in\mathbb{R}^{2^k}$ denote the vector of energies of the states in $V_k$, and let $\mathbf{q}^{(k)}\in\mathbb{R}^{2^k}$ denote the corresponding segment of column $k$ of the correction tensor:

$$
E^{(k)}_j=E(j),\qquad q^{(k)}_j=Q_{jk},\qquad j=0,\ldots,2^k-1.
$$

It follows from the definition of the correction tensor that

$$
E(j+2^k)=E(j)+Q_{jk}.
$$

Consequently, given the vector $\mathbf{E}^{(k)}$, we can construct the vector $\mathbf{E}^{(k+1)}$ according to the rule

$$
\boxed{\mathbf{E}^{(k+1)}=\begin{pmatrix}\mathbf{E}^{(k)}\\\mathbf{E}^{(k)}+\mathbf{q}^{(k)}\end{pmatrix}.}
$$

Thus, at each iteration, the number of known energies doubles through $2^k$ independent additions. All the required corrections correspond to flipping the same bit $k$, allowing common terms to be reused in their computation.

It remains to construct the correction vector $\mathbf{q}^{(k)}$ while eliminating redundant computations within the corresponding tensor contraction.

## 1.5. Recursive Construction of the Correction Vector

Consider the correction vector $\mathbf{q}^{(k)}$ required for the next doubling of the energy vector. Since for all states $j\in V_k$ bit $k$ is zero, the corresponding spin satisfies $S_{jk}=1$. Consequently, the expression for the energy correction simplifies to

$$
q^{(k)}_j=W_{ki}S_{ji}.
$$

Consider two states $j$ and $j'=j\oplus m_l$ that differ in the value of a single bit $l$, where $l\lt k$. Their corresponding corrections are related by

$$
q^{(k)}_{j'}=W_{ki}S_{ji}(1-2\delta_{il}).
$$

Expanding the brackets and contracting with the Kronecker delta, we obtain

$$
q^{(k)}_{j'}=q^{(k)}_j-2W_{kl}S_{jl}.
$$

Thus, the energy corrections of two states at unit Hamming distance differ by just one term.

We use the same recursive doubling order as in the construction of the energy vector. For all states $j\in V_l$, we have $S_{jl}=1$ and $j\oplus m_l=j+2^l$. Therefore,

$$
\boxed{q^{(k)}_{j+2^l}=q^{(k)}_j-2W_{kl}.}
$$

The initial correction value corresponds to the configuration in which all spins have the same orientation:

$$
q^{(k)}_0=\sum_{i=0}^{N-1}W_{ki}.
$$

By successively performing doublings along the directions $l=0,\ldots,k-1$, we obtain the entire correction vector $\mathbf{q}^{(k)}$, containing $2^k$ elements.

If the coefficients $-2W_{kl}$ are precomputed, obtaining each new element requires exactly one addition. Consequently, constructing the entire correction vector requires $2^k-1$ additions, excluding the computation of the initial value.

## 1.6. Double Recursive Doubling Algorithm

We now combine the derived recurrence relations. The algorithm consists of two nested recursions: the outer recursion constructs the energy vector, while the inner recursion constructs the correction vector.

**Inner recursion.** Let $\mathbf{q}^{(k,l)}$ denote the first $2^l$ elements of the correction vector $\mathbf{q}^{(k)}$. The initial value corresponds to the configuration in which all spins have the same orientation:

$$
\mathbf{q}^{(k,0)}=\left(\sum_{i=0}^{N-1}W_{ki}\right).
$$

Using the recurrence relation from Section 1.5, we successively double the correction vector:

$$
\boxed{\mathbf{q}^{(k,l+1)}=\begin{pmatrix}\mathbf{q}^{(k,l)}\\\mathbf{q}^{(k,l)}-2W_{kl}\end{pmatrix},\qquad l=0,\ldots,k-1.}
$$

Here, the constant $-2W_{kl}$ is added to each element of the vector. After $k$ doublings, we obtain the complete correction vector $\mathbf{q}^{(k)}=\mathbf{q}^{(k,k)}$ of length $2^k$.

**Outer recursion.** The initial energy vector $\mathbf{E}^{(0)}=(0)$ corresponds to the configuration in which all vertices belong to the same set. At each stage, we use the constructed correction vector to double the energy vector:

$$
\boxed{\mathbf{E}^{(k+1)}=\begin{pmatrix}\mathbf{E}^{(k)}\\\mathbf{E}^{(k)}+\mathbf{q}^{(k)}\end{pmatrix},\qquad k=0,\ldots,N-2.}
$$

After $N-1$ doublings, we obtain the complete energy vector of the reduced space:

$$
\mathbf{E}=\mathbf{E}^{(N-1)}\in\mathbb{R}^{2^{N-1}}.
$$

Thus, Hamiltonian construction reduces to two nested vector-doubling procedures. All additions within a single doubling step are independent and can be performed in parallel. Neither the spin configuration matrix $S$ nor the correction tensor $Q$ needs to be constructed explicitly.

## 1.7. Hamiltonian Construction Without an Auxiliary Correction Array

The energy vector of length $2^{N-1}$ can be allocated in advance. At stage $k$, its first $2^k$ elements already contain known energies, while the next $2^k$ elements have not yet been filled. This unused segment is used to construct the correction vector $\mathbf{q}^{(k)}$.

Once the inner recursion is complete, the corrections are overwritten with the new energies directly in the same segment of the array:

$$
\boxed{\mathbf{E}[j+2^k]\leftarrow\mathbf{E}[j]+\mathbf{E}[j+2^k],\qquad j\in V_k.}
$$

Thus, no separate correction array is required. However, the corrections themselves are still written to global memory and subsequently read when computing the new energies. To reduce these memory accesses, we compute each correction directly when constructing the corresponding energy.

## 1.8. Local Correction Updates

In the double recursive doubling algorithm, the entire correction vector is constructed first, and the new energies are then computed. However, each correction is used only once to compute its corresponding energy. Therefore, instead of constructing and storing the entire vector, it is sufficient to update a single scalar correction sequentially and immediately use it to compute the energy.

### Sequential Updates

As established in Section 1.5, flipping a free bit $l$ changes the correction by a single term:

$$
\boxed{q^{(k)}_{j\oplus m_l}=q^{(k)}_j-2W_{kl}S_{jl}.}
$$

To ensure that only one bit changes at each transition between configurations, we traverse the states in $V_k$ in binary Gray code order. The state index at step $b$ is given by

$$
j(b)=b\oplus\left\lfloor\frac{b}{2}\right\rfloor,\qquad b=0,\ldots,2^k-1.
$$

For example, for $k=3$ the traversal order is $0,1,3,2,6,7,5,4$. When moving from step $b-1$ to step $b$, bit $l$ is flipped, corresponding to the least significant set bit of $b$.

At each outer stage, we start with the correction $q^{(k)}_0=\sum_{i=0}^{N-1}W_{ki}$. For each subsequent state, we update the current correction using the recurrence relation above and immediately compute the new energy:

$$
\boxed{E(j+2^k)=E(j)+q^{(k)}_j.}
$$

Despite the traversal in Gray code order, the energies are stored at their original binary indices. The resulting Hamiltonian vector therefore retains the standard ordering of states.

Thus, the inner recursion is replaced by sequential updates of a single correction, while the outer energy doubling is retained. The complete correction vector is never constructed, even temporarily. In a single-threaded CPU implementation, this algorithm can be executed in a single compiled loop, reusing a register for the current correction.

### Parallel Local Updates

For efficient execution on a GPU, the computations must be distributed among independent threads so that each correction is computed directly by the thread responsible for the corresponding energy.

Let $P\geq 0$ be a configurable algorithm parameter, and let $p=\min(P,N-1)$. We use $2^p$ logical threads. The thread with index $a$ is assigned all states whose $p$ least significant bits match the binary representation of $a$:

$$
\boxed{j=a+2^p b,\qquad a=0,\ldots,2^p-1,\qquad b=0,\ldots,2^{N-1-p}-1.}
$$

Each thread independently computes the initial energy $E(a)$ using the quadratic form from Section 1.1. It then performs the outer doublings over bits $k=p,\ldots,N-2$.

With this assignment, flipping bit $k\geq p$ does not change the thread index:

$$
j+2^k=a+2^p\left(b+2^{k-p}\right).
$$

Consequently, the original and new energies belong to the same thread. At each outer stage, the thread computes the initial correction $q^{(k)}_a=W_{ki}S_{ai}$ and then updates it sequentially by traversing the remaining free bits in Gray code order. The current state index is given by

$$
j=a+2^p\left(b\oplus\left\lfloor\frac{b}{2}\right\rfloor\right),\qquad b=0,\ldots,2^{k-p}-1.
$$

Each thread computes its assigned energies independently, so all outer doublings can be performed within a single CUDA kernel launch without inter-thread synchronization. For a fixed $b$, neighboring threads access adjacent array elements, enabling coalesced global memory access.

The parameter $P$ determines the number of logical threads and the workload assigned to each of them. Its value is selected experimentally, taking into account the GPU architecture, SM utilization, and the cost of independently computing the initial energies and corrections. The number of logical threads need not equal the number of physical CUDA cores.

## 1.9. Comparison of Computational and Space Complexity

At stage $k$, the double recursive doubling algorithm requires $2^k-1$ additions to construct the corrections and $2^k$ additions to compute the new energies. The total number of additions after preprocessing the adjacency matrix is

$$
\boxed{A(N)=\sum_{k=0}^{N-2}(2^{k+1}-1)=2^N-N-1.}
$$


With sequential local updates, the number of additions remains the same: at stage $k$, there are $2^k-1$ correction updates and $2^k$ new energy computations. Including the computation of the initial corrections, the overall arithmetic complexity is $O(N^2+2^{N-1})$. The additional cost of identifying the flipped bit is not included in the above addition count.

With parallel local updates, each of the $2^p$ threads independently computes its initial energy in $O(N^2)$ operations and its initial correction at each remaining outer stage in $O(N)$ operations. Therefore, the overall arithmetic complexity is bounded above by $O(N^2 2^p+2^{N-1})$. For a fixed $P$, the asymptotic complexity matches that of double recursive doubling.

The following table compares the methods when explicitly constructing the entire reduced energy vector. Let $M$ denote the number of graph edges. The space complexity includes both the output array and the input graph representation.

| Method | Arithmetic complexity | Space complexity |
| --- | --- | --- |
| Direct matrix multiplication | $O(N4^{N-1})$ | $O(4^{N-1})$ |
| Direct tensor contraction (with explicit storage of $S$) | $O(N^2 2^{N-1})$ | $O(N^2+N2^{N-1})$ |
| Independent summation over edges (edge list) | $O((M+1)2^{N-1})$ | $O(N+M+2^{N-1})$ |
| Incremental computation in Gray code order (dense graph) | $O(N2^{N-1})$ | $O(N^2+2^{N-1})$ |
| Double recursive doubling (in-place) | $O(N^2+2^{N-1})$ | $O(N^2+2^{N-1})$ |
| Local updates (CPU) | $O(N^2+2^{N-1})$ | $O(N^2+2^{N-1})$ |
| Parallel local updates (GPU) | $O(N^2 2^p+2^{N-1})$ | $O(N^2+2^{N-1})$ |


Local updates, like in-place double doubling, require no additional exponentially growing array. However, local updates do not write intermediate corrections to the main array: computing a new energy requires only reading the original energy and writing the result. In an idealized model of memory traffic for the main arrays, this reduces the number of memory accesses from approximately five to two per new energy (excluding caching, initialization, and coefficient reads).

The estimates presented above are theoretical. Actual performance depends on memory access patterns, register pressure, the degree of parallelism, and sequential dependencies in correction updates. The algorithms are exact in real arithmetic; sequential correction updates may accumulate rounding errors.

This section uses the positive cut value $E(j)$. The software implementation minimizes $-E(j)$, so the signs of the energies and corrections are reversed.
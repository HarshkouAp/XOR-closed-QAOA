# 2. Efficient implementation of the mixing operator

## 2.1. Problem formulation

Consider the Max-Cut problem using the notation introduced in Section 1. Let $N$ be the number of graph vertices (qubits), and let $j$ be the index of the computational basis state $|j\rangle=|x_{N-1}\ldots x_0\rangle$:

$$
j=\sum_{k=0}^{N-1}2^k x_k(j),\qquad x_k(j)\in\{0,1\}.
$$

The quantum state is represented by a vector of $2^N$ complex amplitudes:

$$
|\psi\rangle=\sum_{j=0}^{2^N-1}\psi_j|j\rangle.
$$

In the standard QAOA algorithm, the mixing Hamiltonian is given by

$$
H_M=\sum_{k=0}^{N-1}X_k.
$$

Since the Pauli operators $X_k$ commute pairwise, the mixing operator can be expressed as a product of $N$ individual operators:

$$
\boxed{U_M(\beta)=e^{-i\beta H_M}=\prod_{k=0}^{N-1}U_k(\beta).}
$$

Each of these operators is defined by

$$
U_k(\beta)=e^{-i\beta X_k}=\cos\beta\,I-i\sin\beta\,X_k.
$$

Unlike the phase operator $e^{-i\gamma H_C}$, which acts on each amplitude independently, the mixing operator couples amplitudes of different states. Sequential application of the $N$ operators $U_k$ requires reading and rewriting the entire state vector $N$ times.

The aim of the proposed method is to reduce the number of passes over the state vector. To this end, we combine several mixing operations and apply them to small groups of amplitudes, keeping intermediate results in GPU registers. The groups themselves can be determined before the QAOA simulation begins.

## 2.2. XOR representation of the mixing operation

The Pauli operator $X_k$ flips bit $k$ of a basis state. When states are indexed by integers, this bit flip can be expressed using the bitwise XOR operation:

$$
\boxed{X_k|j\rangle=|j\oplus m_k\rangle,\qquad m_k=2^k.}
$$

For example, in a four-qubit system, applying $X_2$ to the state $|0001\rangle$ yields the state $|0101\rangle$, since

$$
0001_2\oplus0100_2=0101_2.
$$

Let us apply $X_k$ to an arbitrary quantum state:

$$
X_k|\psi\rangle=\sum_{j=0}^{2^N-1}\psi_j|j\oplus m_k\rangle=\sum_{j=0}^{2^N-1}\psi_{j\oplus m_k}|j\rangle.
$$

The last equality follows from the fact that applying the same XOR mask twice restores the original index. Thus, the action of $X_k$ reduces to a permutation of amplitudes:

$$
(X_k\psi)_j=\psi_{j\oplus m_k}.
$$

Let $c_\beta=\cos\beta$ and $s_\beta=\sin\beta$. The application of the operator $U_k$ is then given by

$$
\boxed{\psi'_j=c_\beta\psi_j-i s_\beta\psi_{j\oplus m_k}.}
$$

If $j'=j\oplus m_k$, then $j'\oplus m_k=j$. Consequently, the amplitudes $\psi_j$ and $\psi_{j'}$ are transformed jointly:

$$
\boxed{\begin{pmatrix}\psi'_j\\\psi'_{j'}\end{pmatrix}=\begin{pmatrix}c_\beta&-i s_\beta\\-i s_\beta&c_\beta\end{pmatrix}\begin{pmatrix}\psi_j\\\psi_{j'}\end{pmatrix}.}
$$

For a nonzero mask, the entire state vector is partitioned into independent pairs of amplitudes. For example, the mask $m_0=1$ couples the pairs $(0,1)$, $(2,3)$, $(4,5)$, and so on. Each pair can be processed independently of the others, provided that both original amplitudes are read before they are overwritten.

## 2.3. Mixing operator in the reduced space

Section 1.2 showed that the Max-Cut energy is invariant under simultaneous inversion of all spins. We now show that this symmetry is also preserved during QAOA quantum evolution and then determine the action of the mixing operator in the reduced space.

### Preservation of global symmetry

Introduce the global inversion operator:

$$
P=\prod_{k=0}^{N-1}X_k.
$$

It flips all bits of the state:

$$
P|j\rangle=|\bar j\rangle,\qquad \bar j=j\oplus(2^N-1).
$$

The Max-Cut problem Hamiltonian is given by

$$
H_C=\frac12\sum_{0\leq i\lt j\lt N}W_{ij}(I-Z_iZ_j).
$$

Since $XZ=-ZX$ and $X^2=I$, global inversion changes the sign of each operator $Z_i$:

$$
PZ_iP=X_iZ_iX_i=-Z_i.
$$

However, the Max-Cut Hamiltonian contains only products of two $Z$ operators:

$$
PZ_iZ_jP=(PZ_iP)(PZ_jP)=Z_iZ_j.
$$

Therefore, $PH_CP=H_C$. Taking into account that $P^2=I$, we obtain $[H_C,P]=0$. The mixing Hamiltonian $H_M$ also commutes with $P$, since it consists of $X_k$ operators:

$$
\boxed{[H_C,P]=[H_M,P]=0.}
$$

Consequently, the phase operator and the mixing operator preserve the symmetry of the quantum state. Indeed, if $P|\psi\rangle=|\psi\rangle$ and the operator $U$ commutes with $P$, then

$$
P(U|\psi\rangle)=UP|\psi\rangle=U|\psi\rangle.
$$

The standard QAOA initial state possesses this symmetry, since $X|+\rangle=|+\rangle$:

$$
|\psi^{(0)}\rangle=|+\rangle^{\otimes N},\qquad P|\psi^{(0)}\rangle=|\psi^{(0)}\rangle.
$$

Thus, $P|\psi\rangle=|\psi\rangle$ holds throughout the evolution. Comparing the coefficients of identical basis states gives

$$
P|\psi\rangle=\sum_{j=0}^{2^N-1}\psi_{\bar j}|j\rangle=\sum_{j=0}^{2^N-1}\psi_j|j\rangle.
$$

Hence,

$$
\boxed{\psi_j=\psi_{\bar j}.}
$$

In other words, the amplitudes of complementary states are equal not only initially but also at every stage of QAOA.

### State vector reduction

From each complementary pair, choose the state whose most significant bit is zero ($x_{N-1}=0$). For example, in a four-qubit system, the state $|0001\rangle$ represents the pair $|0001\rangle$ and $|1110\rangle$.

To preserve normalization, introduce a basis of the symmetric subspace:

$$
\boxed{|j\rangle_+=\frac{|j\rangle+|\bar j\rangle}{\sqrt{2}},\qquad j=0,\ldots,2^{N-1}-1.}
$$

The coefficients in this basis are $\widetilde\psi_j=\sqrt{2}\psi_j$. As a result, only $2^{N-1}$ amplitudes need to be stored instead of $2^N$, while the quantum state can still be reconstructed exactly.

Hereafter, $\psi_j$ denotes the amplitudes of the reduced normalized vector. Its initial components are given by

$$
\psi_j^{(0)}=\frac{1}{\sqrt{2^{N-1}}}.
$$

### XOR masks in the reduced space

Flipping any of the $N-1$ least significant bits leaves the most significant bit of the representative state equal to zero. Therefore, for $k=0,\ldots,N-2$, the indexing rule remains unchanged:

$$
X_k|j\rangle_+=|j\oplus2^k\rangle_+.
$$

The operator $X_{N-1}$, which flips the most significant bit, acts differently. Consider a four-qubit example:

$$
|000\rangle_+=\frac{|0000\rangle+|1111\rangle}{\sqrt{2}}.
$$

Apply $X_3$:

$$
X_3|000\rangle_+=\frac{|1000\rangle+|0111\rangle}{\sqrt{2}}=|111\rangle_+.
$$

Thus, in the reduced space, flipping the most significant qubit corresponds to flipping all remaining bits. This also follows from the fact that $P=I$ in the symmetric subspace, and hence $X_{N-1}=\prod_{k=0}^{N-2}X_k$.

In general, all $N$ operations can be expressed through XOR using the following masks:

$$
\boxed{m_k=2^k\quad (k=0,\ldots,N-2),\qquad m_{N-1}=2^{N-1}-1.}
$$

For example, for $N=4$, the reduced vector contains eight amplitudes, and the masks are:

| Operator | XOR mask (binary) | XOR mask (decimal) |
| --- | --- | --- |
| $U_0$ | 001 | 1 |
| $U_1$ | 010 | 2 |
| $U_2$ | 100 | 4 |
| $U_3$ | 111 | 7 |

The mixing rule remains unchanged:

$$
\boxed{\psi'_j=c_\beta\psi_j-i s_\beta\psi_{j\oplus m_k},\qquad j=0,\ldots,2^{N-1}-1.}
$$

Although the last mask is the XOR of all other masks, the corresponding mixing operator cannot be omitted. The equality $X_{N-1}=\prod_{k=0}^{N-2}X_k$ does not imply that the exponential of this product equals the product of exponentials. Thus, reducing the vector by a factor of two preserves all $N$ mixing operations.

For $N=2$, both masks equal 1, so the corresponding operations can be combined into a single operation with angle $2\beta$. For $N=1$, the mask is zero and mixing reduces to the scalar phase $e^{-i\beta}$. In what follows, we consider $N\geq2$.

## 2.4. Construction of the XOR closure

Suppose that instead of performing one mixing operation, we want to perform two without writing the intermediate result to global memory. To do so, we need to determine which amplitudes must be loaded into registers simultaneously.

Consider a four-qubit system and select the operations $U_0$ and $U_1$ with masks $001_2$ and $010_2$. Start with the amplitude $\psi_0$.

To perform $U_0$, the amplitude with index $000_2$ requires a partner with index

$$
000_2\oplus001_2=001_2.
$$

Initially, it is therefore sufficient to load the amplitudes $\psi_0$ and $\psi_1$. However, when subsequently performing $U_1$, each of these amplitudes also requires a partner under the second mask:

$$
000_2\oplus010_2=010_2,
$$

$$
001_2\oplus010_2=011_2.
$$

Consequently, the amplitudes $\psi_2$ and $\psi_3$ must also be loaded. Let us check whether any other amplitudes are required to perform both operations on all four elements:

| Index $j$ | $j\oplus001_2$ | $j\oplus010_2$ |
| --- | --- | --- |
| 000 | 001 | 010 |
| 001 | 000 | 011 |
| 010 | 011 | 000 |
| 011 | 010 | 001 |

All required partners are already contained within the group. Therefore, both mixing operations can be performed on the four amplitudes without accessing the remaining elements of the state vector.

The resulting set of masks is called the **XOR closure**: it contains the zero mask, the original masks, and the XOR results of all their possible combinations.

$$
\boxed{V_A=\{0,m_0,m_1,m_0\oplus m_1\}=\{0,1,2,3\}.}
$$

Here, $A=\{0,1\}$ is the set of indices of the selected operators. The zero mask is needed to include the original amplitude itself.

### Constructing the closure for an arbitrary set of masks

Let $A=\{k_0,\ldots,k_{q-1}\}$ be a set of $q$ operations. Start with the set $V^{(0)}=\{0\}$. When adding the next mask, retain all previously obtained elements and add the results of XORing them with the new mask:

$$
\boxed{V^{(l+1)}=V^{(l)}\cup\{v\oplus m_{k_l}:v\in V^{(l)}\},\qquad l=0,\ldots,q-1.}
$$

After adding all masks, we obtain $V_A=V^{(q)}$. For example, for masks 1, 2, and 4, the construction proceeds as follows:

| Mask being added | XOR closure |
| --- | --- |
| — | 0 |
| 1 | 0, 1 |
| 2 | 0, 1, 2, 3 |
| 4 | 0, 1, 2, 3, 4, 5, 6, 7 |

If the new mask is not already contained in the constructed closure, the number of its elements doubles. If it is already contained in the closure, no new elements are generated. Thus, for $q$ independent masks, the closure contains $2^q$ elements. In general, if the number of linearly independent masks (the rank of the set) is $r$, then

$$
\boxed{|V_A|=2^r.}
$$

In our reduced mixer, all proper subsets of masks are independent: the ordinary masks flip different bits, while the special mask also flips bits not covered by the selected ordinary masks. The only dependency arises when all $N$ masks are combined, since

$$
m_{N-1}=m_0\oplus m_1\oplus\ldots\oplus m_{N-2}.
$$

Therefore, for a group that does not contain all mixing operations, we can subsequently assume $r=q$. For the complete set of $N$ masks, the closure size is $2^{N-1}$.

## 2.5. Partitioning the state vector into independent groups of amplitudes

The constructed closure makes it possible to obtain a group of amplitudes around any initial index $j_0$. It is sufficient to apply all elements of the closure to this index:

$$
\boxed{C_{j_0}^{(A)}=\{j_0\oplus v:v\in V_A\}.}
$$

Return to the four-qubit example. Since all mixing operations commute, partition them into two groups: $A_0=\{0,1\}$ and $A_1=\{2,3\}$. Each group of operations corresponds to one pass over the state vector.

In the first pass, the closure of masks 1 and 2 is already known: $V_{A_0}=\{0,1,2,3\}$. For the initial index $j_0=0$, we obtain the group $(0,1,2,3)$, and for the first unused index $j_0=4$, we obtain the group $(4,5,6,7)$.

In the second pass, we use masks 4 and 7. Construct their closure in the same way:

$$
V_{A_1}=\{0,4,7,4\oplus7\}=\{0,4,7,3\}.
$$

For initial index 0, we obtain the group $(0,4,7,3)$, and for the first unused index 1, we obtain the group $(1,5,6,2)$.

Thus, the amplitudes are distributed among computational threads as follows:

| Pass | Operations | Amplitude indices of thread 0 | Amplitude indices of thread 1 |
| --- | --- | --- | --- |
| 1 | $U_0,U_1$ | 0, 1, 2, 3 | 4, 5, 6, 7 |
| 2 | $U_2,U_3$ | 0, 4, 7, 3 | 1, 5, 6, 2 |

The locations of the amplitudes in global memory remain unchanged. Only the set of indices used by each thread to load and store amplitudes changes.

Why is this partition always valid? If two groups share at least one index, all elements of both groups can be obtained from that index by applying the same XOR masks. Hence, the two groups are identical. Otherwise, they are disjoint. Therefore, a closure of rank $r$ partitions the entire reduced state vector into

$$
\boxed{K_A=\frac{2^{N-1}}{2^r}=2^{N-1-r}}
$$

independent groups of $2^r$ amplitudes each. Within a single pass, each group can be processed independently of the others. In the next pass, the partition will generally be different.

## 2.6. Local mixing of amplitudes

It is important not only to determine which amplitudes belong to a group but also to choose a convenient order in which to load them. Consider the first thread of the second pass. Load the amplitudes in the order in which the XOR closure was constructed, $(0,4,7,3)$:

| Local index $t$ | Global index $j$ | Local amplitude |
| --- | --- | --- |
| 00 | 0 | $z_0=\psi_0$ |
| 01 | 4 | $z_1=\psi_4$ |
| 10 | 7 | $z_2=\psi_7$ |
| 11 | 3 | $z_3=\psi_3$ |

Now determine which pairs must be mixed:

| Operation | Global pairs | Local pairs | Local XOR mask |
| --- | --- | --- | --- |
| $U_2$ | (0,4), (7,3) | (0,1), (2,3) | 01 |
| $U_3$ | (0,7), (4,3) | (0,2), (1,3) | 10 |

Although the global masks are 4 and 7, both operations are represented by ordinary single-bit masks in the local indexing scheme. The same local mixing order is used in the first pass and in all other groups of two independent masks.

In general, for $q$ independent masks, enumerate the elements of the closure using a local index $t$ ranging from 0 to $2^q-1$. Each bit $t_l$ indicates whether the mask $m_{k_l}$ is included in the corresponding XOR combination:

$$
v(t)=\bigoplus_{l=0}^{q-1}t_lm_{k_l},\qquad t_l\in\{0,1\}.
$$

Let $a$ be the amplitude group index and $g(a)$ its initial global index. The global index of any amplitude is then determined by

$$
\boxed{j(a,t)=g(a)\oplus v(t).}
$$

Applying the mask $m_{k_l}$ adds it to the XOR combination or removes it if it was already present. In the local index, this corresponds to flipping bit $l$:

$$
j(a,t)\oplus m_{k_l}=j(a,t\oplus2^l).
$$

Consequently, after loading the amplitudes into the local vector $z_t=\psi_{j(a,t)}$, all mixing operations can be performed according to a single rule:

$$
\boxed{z'_t=c_\beta z_t-i s_\beta z_{t\oplus2^l}.}
$$

The global indices and original masks are needed only to load and store amplitudes. Within a group, the same pairwise mixing algorithm is used regardless of which global masks have been combined.

If a single group contains all $N$ operations, the $N-1$ ordinary masks are sufficient for local indexing. The last operation is performed using the local mask $2^{N-1}-1$.

## 2.7. Choosing the XOR closure size

In the preceding sections, we combined two mixing operations at a time. In practice, more operations can be combined. The limitation is determined by how many amplitudes can simultaneously fit into the fast computational resources of the GPU.

Consider the case in which one group of amplitudes is stored in the registers of a single CUDA thread. Storing a closure of rank $r$ requires $2^r$ complex amplitudes. In `complex64` format, each amplitude occupies two 32-bit registers; in `complex128` format, it occupies four.

| Closure rank $r$ | Amplitudes per thread | Registers for `complex64` | Registers for `complex128` |
| --- | --- | --- | --- |
| 2 | 4 | 8 | 16 |
| 3 | 8 | 16 | 32 |
| 4 | 16 | 32 | 64 |
| 5 | 32 | 64 | 128 |
| 6 | 64 | 128 | 256 |
| 7 | 128 | 256 | 512 |

Let $R$ be the permissible number of registers per thread, $R_{\mathrm{aux}}$ the number of registers required for indices, coefficients, and temporary variables, and $b_R$ the number of registers per complex amplitude. The condition for storing the entire closure in registers is then

$$
b_R2^r+R_{\mathrm{aux}}\leq R.
$$

This gives an upper bound on the maximum closure rank (provided that enough registers are available to store at least one amplitude):

$$
\boxed{r_{\max}=\left\lfloor\log_2\left(\frac{R-R_{\mathrm{aux}}}{b_R}\right)\right\rfloor.}
$$

For independent masks, $r=q$, so the same formula determines the maximum number of operations that can be combined. For example, with a hardware limit of 255 registers per thread, it is theoretically possible to store up to 64 `complex64` amplitudes (six independent masks) or up to 32 `complex128` amplitudes (five masks), provided that the auxiliary variables fit into the remaining registers.

However, the largest closure does not necessarily yield the highest performance. Increasing the number of registers per thread reduces the number of threads that can reside simultaneously on a single SM. Furthermore, when registers are insufficient, the compiler may spill variables to CUDA local memory, which is physically located in device memory (register spilling). The practical closure size must therefore be selected experimentally.

## 2.8. Grouping operations within a complete mixing layer

Since all $N$ mixing operations commute, we can choose not only the number of operations in each group but also their composition and execution order.

Let $Q$ be the chosen maximum number of independent masks that can be processed simultaneously. If $1\leq Q\lt N-1$, then, by filling each group with up to $Q$ operations, a complete mixing layer can be executed in

$$
\boxed{L=\left\lceil\frac{N}{Q}\right\rceil}
$$

passes over the state vector. If $Q\geq N-1$, all $N$ masks can be combined into a single pass, but this requires storing the entire reduced state vector locally.

For example, for eight qubits with $Q=4$, the following partitions can be used:

| Variant | First pass | Second pass |
| --- | --- | --- |
| 1 | $U_0,U_1,U_2,U_3$ | $U_4,U_5,U_6,U_7$ |
| 2 | $U_0,U_2,U_4,U_6$ | $U_1,U_3,U_5,U_7$ |
| 3 | $U_0,U_1,U_2,U_7$ | $U_3,U_4,U_5,U_6$ |

All eight operations are performed in each case, so the mathematical result is identical. However, the locations of the amplitudes that each thread must load differ.

For example, the closure of masks $1,2,4,8$ consists of consecutive indices from 0 to 15. The closure of masks $1,4,16,64$ contains the same number of elements, but they are distributed throughout the state vector. However, contiguous placement of the amplitudes assigned to a single thread is not necessarily optimal: for a GPU, what matters is which addresses are requested simultaneously by neighboring threads within a warp.

Thus, the composition of the groups should be chosen with consideration of both register memory and the coalescing of global memory accesses. This optimization does not alter the mathematical formulation of the QAOA algorithm. Operations may be reordered only within a single mixing layer, not across the phase operator.

## 2.9. Precomputation of the execution plan

XOR closures depend exclusively on the number of qubits and the selected set of masks. They do not depend on the graph structure, amplitude values, or variational parameters. The entire mixing plan can therefore be constructed in advance, before running QAOA.

For each pass, it is sufficient to store the ordered closure $v(t)$, the rule for computing the initial group index $g(a)$, and the sequence of local mixing operations. There is no need to store explicitly the indices of all amplitudes in every group: they are computed directly using the formula $j(a,t)=g(a)\oplus v(t)$.

### Computing the initial group index

For ordinary masks $m_k=2^k$, the rule is simple: the bits corresponding to the selected masks are set to zero, and the bits of the group index $a$ are placed in the remaining bit positions.

For example, for four qubits and masks 1 and 2, the two least significant bits determine the amplitude index within the group, while the most significant bit determines the group index itself. The initial indices are 0 and 4. Consequently,

$$
g(a)=4a,\qquad j(a,t)=4a+t.
$$

If the $q$ ordinary masks correspond to consecutive bits starting at position $d$, the global index can be computed by inserting the $q$ bits of the local index $t$ into the group index $a$:

$$
\boxed{j(a,t)=(a\bmod 2^d)+2^dt+2^{d+q}\left\lfloor\frac{a}{2^d}\right\rfloor.}
$$

In CUDA, this formula is implemented using bit shifts and masking. For nonconsecutive masks, the same rule applies, but the bits are inserted individually into their corresponding positions.

If the set includes the special mask $m_{N-1}=2^{N-1}-1$, one additional free bit not covered by the ordinary masks must be fixed. Otherwise, different initial indices may describe the same group.

For example, for masks $100_2$ and $111_2$, fix bits 2 and 1 to zero. Bit 2 corresponds to the ordinary mask, while bit 1 serves as a pivot bit: it changes only when the special mask is applied. The remaining bit 0 determines the group index. We obtain initial indices 0 and 1, and hence

$$
\boxed{j(a,t)=a\oplus4t_0\oplus7t_1.}
$$

For $a=0$ and $a=1$, the resulting groups are $(0,4,7,3)$ and $(1,5,6,2)$, respectively.

In general, in the presence of the special mask and $q-1$ ordinary masks, set the positions corresponding to the ordinary masks and one additional free position to zero. Place the bits of the group index in the remaining $N-1-q$ positions. The chosen pivot bit uniquely determines whether the special mask has been applied, so each global index corresponds to exactly one group and one local index. If all $N$ masks are combined, there is only one group, and its initial index is zero.

### Execution plan size

Consider $N=24$ and $Q=4$. The reduced vector contains $2^{23}$ amplitudes, and a complete layer is executed in six passes. Storing all global indices in `uint32` format would require 192 MiB, whereas storing six closures of 16 masks each requires only 384 bytes. Only a few additional indexing parameters are needed.

The plan can be reused across all QAOA layers, all iterations of the classical optimizer, and different graphs of the same size. For RQAOA and LS-RQAOA, plans can be prepared in advance for all required problem sizes, provided that the standard mixer and global symmetry are preserved. The choice of an optimal plan may take into account preliminary benchmarking results on the target GPU.

## 2.10. Execution of the plan on the GPU

Once the plan has been constructed, one group of amplitudes is assigned to each CUDA thread. Consider a group of $q$ independent masks. The thread determines the initial group index and loads all $2^q$ amplitudes:

$$
z_t\leftarrow\psi_{g(a)\oplus v(t)},\qquad t=0,\ldots,2^q-1.
$$

Next, the $q$ local mixing operations are performed sequentially. For operation $l$, the pairs $(t,t\oplus2^l)$ are mixed. To process each pair exactly once, it is sufficient to select indices $t$ for which bit $l$ is zero. Denoting the original amplitudes of the pair by $u=z_t$ and $v=z_{t\oplus2^l}$, we obtain

$$
z_t\leftarrow c_\beta u-i s_\beta v,\qquad z_{t\oplus2^l}\leftarrow c_\beta v-i s_\beta u.
$$

After all operations have been completed, the thread writes the result back to the original indices:

$$
\psi_{g(a)\oplus v(t)}\leftarrow z_t.
$$

Pseudocode for a single pass with independent masks:

```text
parallel for a = 0, ..., 2^(N-1-q)-1:
    base = g(a)
    for t = 0, ..., 2^q-1:
        z[t] = psi[base XOR closure[t]]

    for l = 0, ..., q-1:
        for t = 0, ..., 2^q-1 with bit l equal to 0:
            partner = t XOR (1 << l)
            u = z[t]
            v = z[partner]
            z[t]       = c_beta*u - i*s_beta*v
            z[partner] = c_beta*v - i*s_beta*u

    for t = 0, ..., 2^q-1:
        psi[base XOR closure[t]] = z[t]
```

All groups within a pass are processed in parallel, and each amplitude belongs to exactly one thread. The state vector can therefore be updated directly in the original array (in-place), without inter-thread synchronization within a pass. In the next pass, the partition changes, so it must begin only after the previous pass has completed. This is ensured by launching CUDA kernels sequentially in the same CUDA stream.

To actually keep the amplitudes in registers, the closure size should be specified at CUDA kernel compile time, and the local mixing loops should be unrolled. Simply declaring a local array does not guarantee that it will reside in registers: this depends on the compiler, the indexing scheme, and register pressure.

When assigning one group to a thread, it is desirable that neighboring threads access neighboring global addresses for the same local index. For example, for the $q$ most significant ordinary masks,

$$
j(a,t)=a+2^{N-1-q}t.
$$

For a fixed $t$, neighboring values of $a$ yield neighboring addresses, which is favorable for memory coalescing.

If the closure is too large for a single thread, the amplitudes can be distributed among threads within a warp. For example, for five independent masks, one of the 32 amplitudes can be stored in each thread, and partner amplitudes can be exchanged using `__shfl_xor_sync`. For larger groups, the registers of multiple threads can be combined, or shared memory within a CUDA block can be used. The distribution scheme and the cost of inter-thread communication must then be taken into account when choosing the plan.

## 2.11. Computational complexity and memory traffic reduction

In sequential execution, each of the $N$ mixing operators processes $2^{N-2}$ pairs of amplitudes of the reduced vector. The total number of pairwise transformations per layer is

$$
\boxed{A_M(N)=N2^{N-2}.}
$$

Combining operations does not change this number: the same pairs are mixed in a different order, with intermediate amplitudes stored in registers. Thus, the arithmetic complexity of both implementations is $O(N2^{N-1})$. An exception to this count is possible for $N=2$, if the two identical operations are combined into a single operation with twice the angle.

The advantage of the XOR closure is not a reduction in the number of arithmetic operations, but a reduction in the number of global memory accesses. Let $b$ be the size of one complex amplitude in bytes. In the conventional implementation, the entire vector is read and written $N$ times; when operations are combined, it is read and written only $L$ times:

$$
D_{\mathrm{seq}}=2Nb\,2^{N-1},\qquad D_{\mathrm{XOR}}=2Lb\,2^{N-1}.
$$

Consequently, the ideal reduction in logical amplitude traffic for $1\leq Q\lt N-1$ is

$$
\boxed{\frac{D_{\mathrm{seq}}}{D_{\mathrm{XOR}}}=\frac{N}{L}=\frac{N}{\lceil N/Q\rceil}.}
$$

For example, for $N=25$, the reduced vector in `complex64` format occupies 128 MiB. A single pass requires reading and writing 128 MiB, amounting to 256 MiB of logical amplitude traffic.

| Maximum number of masks $Q$ | Number of passes $L$ | Amplitudes in the largest group | Traffic per layer (MiB) | Traffic reduction factor |
| --- | --- | --- | --- | --- |
| 1 | 25 | 2 | 6400 | 1.00 |
| 2 | 13 | 4 | 3328 | 1.92 |
| 3 | 9 | 8 | 2304 | 2.78 |
| 4 | 7 | 16 | 1792 | 3.57 |
| 5 | 5 | 32 | 1280 | 5.00 |
| 6 | 5 | 64 | 1280 | 5.00 |

In this example, the number of passes is the same for $Q=5$ and $Q=6$. Increasing the closure size from 32 to 64 amplitudes therefore does not reduce the traffic of the complete layer, but may increase register pressure.

Both implementations require $O(2^{N-1})$ global memory to store the state vector (excluding the energy vector common to both). With a compact execution plan, no additional global amplitude arrays or large index tables are required. The additional working memory amounts to $2^r$ complex amplitudes per group being processed simultaneously.

Thus, the proposed implementation consists of two parts. During the preparation stage, the permissible closure size, the composition of the operation groups, the XOR closures, and the amplitude indexing rules are determined. During simulation, this plan is repeatedly used to load amplitudes, perform local mixing, and write back the result. As a result, the mathematical exactness of the algorithm is preserved, while intermediate global memory accesses between combined operations are eliminated, provided that the data reside in the fast local resources of the GPU.

These estimates refer to logical reads and writes of the state vector. They do not guarantee a corresponding speedup or reduction in measured DRAM traffic: actual performance depends on memory access coalescing, caching, register pressure, and inter-thread communication.

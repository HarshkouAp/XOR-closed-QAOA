# 3. Gradient evaluation via adjoint differentiation

## 3.1. Problem statement

Consider the standard QAOA algorithm for the Max-Cut problem using the notation of Sections 1 and 2. Let $p$ be the depth of the quantum circuit, and let $\gamma_l$ and $\beta_l$ be the parameters of the phase operator and the mixing operator in layer $l$, respectively:

$$
U_C(\gamma_l)=e^{-i\gamma_l H_C},\qquad U_M(\beta_l)=e^{-i\beta_l H_M},\qquad H_M=\sum_{k=0}^{N-1}X_k.
$$

The initial state is a uniform superposition. In the normalized reduced space introduced in Section 2.3, it contains $2^{N-1}$ complex amplitudes:

$$
\psi_j^{(0)}=\frac{1}{\sqrt{2^{N-1}}},\qquad j=0,\ldots,2^{N-1}-1.
$$

After sequentially applying $p$ layers, we obtain the final state:

$$
|\psi^{(2p)}\rangle=U_M(\beta_p)U_C(\gamma_p)\ldots U_M(\beta_1)U_C(\gamma_1)|\psi^{(0)}\rangle.
$$

The objective function is defined as the expectation value of the cost Hamiltonian in the final state. Since $H_C$ is diagonal, its evaluation requires only the energy vector $\mathbf{E}$ constructed in Section 1:

$$
F(\vec{\gamma},\vec{\beta})=\langle\psi^{(2p)}\rvert H_C\lvert\psi^{(2p)}\rangle=\sum_{j=0}^{2^{N-1}-1}E(j)\lvert\psi_j^{(2p)}\rvert^2.
$$

To optimize the variational parameters, we need to compute not only the value of $F$ but also its derivatives with respect to all $2p$ parameters:

$$
\nabla F=\left(\frac{\partial F}{\partial\gamma_1},\ldots,\frac{\partial F}{\partial\gamma_p},\frac{\partial F}{\partial\beta_1},\ldots,\frac{\partial F}{\partial\beta_p}\right)^T.
$$

The simplest way to compute the derivatives is to perturb each parameter slightly and repeat the quantum evolution. In this case, however, the number of forward passes through the circuit grows with its depth. Adjoint differentiation makes it possible to compute all derivatives analytically in one forward and one backward pass through the circuit.

In what follows, we use the positive cut value $E(j)$, as in Section 1. When minimizing the negative cut value, the signs of the Hamiltonian and its diagonal elements must be reversed consistently if the same Hamiltonian is used in both the phase operator and the objective function.

## 3.2. Differentiating quantum evolution

First, consider a single parameterized operator:

$$
U(\theta)=e^{-i\theta G},
$$

where $G$ is a Hermitian operator independent of $\theta$, called the generator. The generator of the phase operator is $H_C$, whereas the generator of the mixing operator is $H_M$.

The derivative of the exponential with respect to the parameter is

$$
\frac{\partial U(\theta)}{\partial\theta}=-iGU(\theta).
$$

If $|\psi'\rangle=U(\theta)|\psi\rangle$ and the input state is independent of $\theta$, then

$$
\frac{\partial|\psi'\rangle}{\partial\theta}=-iG|\psi'\rangle.
$$

Thus, to compute the derivative of the state, it is sufficient to know the state after applying the operator and the action of its generator.

In QAOA, however, the objective function is evaluated only after the entire evolution is complete. A change in an intermediate state does not by itself determine the change in the final energy: all subsequent circuit operators must be taken into account.

Consider an example of QAOA with depth $p=1$:

$$
|\psi^{(1)}\rangle=U_C(\gamma)|\psi^{(0)}\rangle,\qquad |\psi^{(2)}\rangle=U_M(\beta)|\psi^{(1)}\rangle.
$$

When the parameter $\gamma$ changes, the state after the phase operator changes first:

$$
\frac{\partial|\psi^{(1)}\rangle}{\partial\gamma}=-iH_C|\psi^{(1)}\rangle.
$$

This change propagates through the mixing operator, so the derivative of the final state is

$$
\frac{\partial|\psi^{(2)}\rangle}{\partial\gamma}=-iU_M(\beta)H_C|\psi^{(1)}\rangle.
$$

For the parameter $\beta$, by contrast, there are no subsequent operators:

$$
\frac{\partial|\psi^{(2)}\rangle}{\partial\beta}=-iH_M|\psi^{(2)}\rangle.
$$

Differentiate the objective function with respect to an arbitrary real parameter $\theta$. Since $H_C$ is Hermitian and independent of the parameter, the two terms in the derivative are complex conjugates of each other:

$$
\frac{\partial F}{\partial\theta}=\left\langle\frac{\partial\psi^{(2)}}{\partial\theta}\middle|H_C\middle|\psi^{(2)}\right\rangle+\left\langle\psi^{(2)}\middle|H_C\middle|\frac{\partial\psi^{(2)}}{\partial\theta}\right\rangle=2\operatorname{Re}\left\langle\psi^{(2)}\middle|H_C\middle|\frac{\partial\psi^{(2)}}{\partial\theta}\right\rangle.
$$

Substituting the state derivatives obtained above and using the identity $\operatorname{Re}(-iz)=\operatorname{Im}(z)$, we obtain

$$
\frac{\partial F}{\partial\beta}=2\operatorname{Im}\langle\psi^{(2)}|H_CH_M|\psi^{(2)}\rangle,
$$

$$
\frac{\partial F}{\partial\gamma}=2\operatorname{Im}\langle\psi^{(2)}|H_CU_M(\beta)H_C|\psi^{(1)}\rangle.
$$

At greater depths, the product of all subsequent operators appears between the objective Hamiltonian and the generator of the parameter of interest. If each derivative is computed independently, the same parts of the circuit must be simulated repeatedly.

## 3.3. Introducing the adjoint state

Let us return to the derivatives for single-layer QAOA. Introduce an additional complex vector obtained by applying the cost Hamiltonian to the final state:

$$
\boxed{|\lambda^{(2)}\rangle=H_C|\psi^{(2)}\rangle.}
$$

Since $H_C$ is diagonal, constructing this vector reduces to element-wise multiplication:

$$
\lambda_j^{(2)}=E(j)\psi_j^{(2)}.
$$

The derivative with respect to $\beta$ can then be written as

$$
\frac{\partial F}{\partial\beta}=2\operatorname{Im}\langle\lambda^{(2)}|H_M|\psi^{(2)}\rangle.
$$

For the derivative with respect to $\gamma$, we obtain

$$
\frac{\partial F}{\partial\gamma}=2\operatorname{Im}\langle\lambda^{(2)}|U_M(\beta)H_C|\psi^{(1)}\rangle.
$$

Instead of applying $U_M$ to the vector on the right, apply the adjoint operator $U_M^\dagger$ to the vector on the left. Denote the result by

$$
\boxed{|\lambda^{(1)}\rangle=U_M^\dagger(\beta)|\lambda^{(2)}\rangle.}
$$

Indeed, $\langle\lambda^{(1)}|=\langle\lambda^{(2)}|U_M(\beta)$. Therefore,

$$
\frac{\partial F}{\partial\gamma}=2\operatorname{Im}\langle\lambda^{(1)}|H_C|\psi^{(1)}\rangle.
$$

Thus, both derivatives have the same structure: we need to compute the inner product of the adjoint state and the result of applying the generator to the ordinary quantum state.

### Generalization to arbitrary depth

Number the phase and mixing operators in their order of application using the index $a=1,\ldots,2p$. For layer $l=1,\ldots,p$, let

$$
U_{2l-1}=U_C(\gamma_l),\qquad U_{2l}=U_M(\beta_l).
$$

In this subsection, $U_a$ denotes an entire phase operator or an entire mixing layer, rather than an individual single-qubit operator from Section 2. Denote the corresponding parameters by $\theta_a$ and the generators by $G_a$. Then

$$
|\psi^{(a)}\rangle=U_a|\psi^{(a-1)}\rangle.
$$

Differentiating the final state with respect to the parameter $\theta_a$, we obtain

$$
\frac{\partial|\psi^{(2p)}\rangle}{\partial\theta_a}=-iU_{2p}\ldots U_{a+1}G_a|\psi^{(a)}\rangle.
$$

Introduce the adjoint state after operator $a$:

$$
|\lambda^{(a)}\rangle=U_{a+1}^\dagger\ldots U_{2p}^\dagger H_C|\psi^{(2p)}\rangle.
$$

Substituting these expressions into the derivative of the objective function, we obtain the fundamental formula of adjoint differentiation:

$$
\boxed{\frac{\partial F}{\partial\theta_a}=2\operatorname{Im}\langle\lambda^{(a)}|G_a|\psi^{(a)}\rangle.}
$$

The adjoint states can be computed sequentially in reverse order:

$$
\boxed{|\lambda^{(2p)}\rangle=H_C|\psi^{(2p)}\rangle,\qquad |\lambda^{(a-1)}\rangle=U_a^\dagger|\lambda^{(a)}\rangle.}
$$

Thus, the adjoint state computed for one parameter is reused to compute the derivative with respect to the preceding parameter. There is no need to repeat the entire remaining part of the circuit.

## 3.4. Backward reconstruction of the quantum state

Computing each derivative requires two vectors: $|\psi^{(a)}\rangle$ and $|\lambda^{(a)}\rangle$. The first can be saved during the forward pass. However, this would require storing the intermediate states of all layers, each containing $2^{N-1}$ complex amplitudes.

Let us exploit the fact that all quantum evolution operators are unitary:

$$
U_a^\dagger U_a=I.
$$

Consequently, the preceding quantum state can be reconstructed from the current one:

$$
\boxed{|\psi^{(a-1)}\rangle=U_a^\dagger|\psi^{(a)}\rangle.}
$$

Compare this with the construction of the adjoint state. Both vectors are propagated backward by exactly the same operator:

$$
\boxed{|\psi^{(a-1)}\rangle=U_a^\dagger|\psi^{(a)}\rangle,\qquad |\lambda^{(a-1)}\rangle=U_a^\dagger|\lambda^{(a)}\rangle.}
$$

As an example, consider QAOA with depth $p=2$.

| Backward pass step | Available states | Derivative computed | Next operation on both vectors |
| --- | --- | --- | --- |
| 1 | $\psi^{(4)},\lambda^{(4)}$ | $\partial F/\partial\beta_2$ | $U_M^\dagger(\beta_2)$ |
| 2 | $\psi^{(3)},\lambda^{(3)}$ | $\partial F/\partial\gamma_2$ | $U_C^\dagger(\gamma_2)$ |
| 3 | $\psi^{(2)},\lambda^{(2)}$ | $\partial F/\partial\beta_1$ | $U_M^\dagger(\beta_1)$ |
| 4 | $\psi^{(1)},\lambda^{(1)}$ | $\partial F/\partial\gamma_1$ | — |

Once the last derivative has been computed, there is no need to reconstruct the initial vectors.

Pseudocode of the method:

```text
psi = initial_state
for l = 1, ..., p:
    psi = phase(psi, gamma[l])
    psi = mixer(psi, beta[l])

F = expectation(psi, E)
lambda = E * psi

for l = p, ..., 1:
    grad_beta[l] = 2 * Im(<lambda | H_M | psi>)
    psi    = mixer(psi, -beta[l])
    lambda = mixer(lambda, -beta[l])

    grad_gamma[l] = 2 * Im(<lambda | H_C | psi>)
    if l > 1:
        psi    = phase(psi, -gamma[l])
        lambda = phase(lambda, -gamma[l])
```

Both evolutions can be performed in-place. As a result, instead of storing the entire trajectory, it is sufficient to store the current quantum state vector and the current adjoint vector. The number of these arrays is independent of the QAOA depth.

### Why the adjoint vector cannot simply be omitted

At the end of the circuit, the adjoint state is defined by the element-wise product $\lambda_j^{(2p)}=E(j)\psi_j^{(2p)}$. It may seem that there is no need to store a second vector: one could simply reconstruct the ordinary state and multiply it by the Hamiltonian again.

However, immediately after the first inverse mixing operation, we obtain

$$
|\lambda^{(2p-1)}\rangle=U_M^\dagger(\beta_p)H_CU_M(\beta_p)|\psi^{(2p-1)}\rangle.
$$

Since $H_C$ and $U_M$ do not commute in general, the transformed Hamiltonian $U_M^\dagger H_CU_M$ differs from the original diagonal Hamiltonian. Therefore, in general, $\lambda_j^{(2p-1)}\neq E(j)\psi_j^{(2p-1)}$.

The role of the second vector is to describe the sensitivity of the final objective function to changes in the current state. If we introduce a small perturbation $|\delta\psi^{(a)}\rangle$ while keeping all subsequent operators fixed, then to first order

$$
\delta F=2\operatorname{Re}\langle\lambda^{(a)}|\delta\psi^{(a)}\rangle.
$$

The ordinary vector contains the result of the preceding evolution, whereas the adjoint vector contains information about the influence of the subsequent evolution on the objective function. Storing the second vector avoids recomputing this information repeatedly. This does not mean that other methods of gradient evaluation necessarily require two vectors.

## 3.5. Evaluating the derivative of the phase operator

Consider the point in the backward pass immediately after the phase operator in the forward circuit. Omit the stage index of the current states $\psi$ and $\lambda$. The generator is the diagonal Hamiltonian $H_C$, so

$$
\boxed{\frac{\partial F}{\partial\gamma_l}=2\sum_{j=0}^{2^{N-1}-1}E(j)\operatorname{Im}(\lambda_j^*\psi_j).}
$$

Computing the imaginary part of the complex product requires only the real and imaginary parts of the two amplitudes:

$$
\operatorname{Im}(\lambda_j^*\psi_j)=\operatorname{Re}(\lambda_j)\operatorname{Im}(\psi_j)-\operatorname{Im}(\lambda_j)\operatorname{Re}(\psi_j).
$$

Thus, the contribution of each pair of amplitudes with the same index is computed independently of the others. The full derivative is obtained by summing these contributions.

After computing the local contribution, both amplitudes must be transformed by the inverse phase operator:

$$
\boxed{\psi_j\leftarrow e^{i\gamma_l E(j)}\psi_j,\qquad \lambda_j\leftarrow e^{i\gamma_l E(j)}\lambda_j.}
$$

Gradient evaluation and backward evolution require the same data: $\psi_j$, $\lambda_j$, and $E(j)$. Therefore, both operations can be performed in a single CUDA kernel without constructing an additional vector $H_C|\psi\rangle$ or performing a separate pass through global memory for the gradient.

## 3.6. Evaluating the derivative of the mixing operator using XOR

Consider the point in the backward pass immediately after the full mixing layer in the forward circuit. Since $H_M=\sum_{k=0}^{N-1}X_k$, the derivative with respect to $\beta_l$ is

$$
\frac{\partial F}{\partial\beta_l}=2\operatorname{Im}\langle\lambda|H_M|\psi\rangle=2\sum_{k=0}^{N-1}\operatorname{Im}\langle\lambda|X_k|\psi\rangle.
$$

Section 2.3 showed that the action of each $X_k$ in the reduced space is determined by the XOR mask $m_k$:

$$
m_k=2^k\quad(k=0,\ldots,N-2),\qquad m_{N-1}=2^{N-1}-1.
$$

Consequently, for $N\geq2$, we have

$$
\boxed{\frac{\partial F}{\partial\beta_l}=2\sum_{k=0}^{N-1}\sum_{j=0}^{2^{N-1}-1}\operatorname{Im}(\lambda_j^*\psi_{j\oplus m_k}).}
$$

As with forward mixing, it is sufficient to work with independent pairs of amplitudes. Consider mask $m_k$ and a pair of indices $j$ and $j'=j\oplus m_k$. In the sum over all indices, two terms correspond to this pair:

$$
\boxed{g_{j,j'}^{(k)}=2\operatorname{Im}(\lambda_j^*\psi_{j'}+\lambda_{j'}^*\psi_j).}
$$

If each unordered pair is processed exactly once, summing these contributions yields the derivative contribution of the corresponding mixing operation. No additional vector $H_M|\psi\rangle$ is required.

For inverse mixing, we need to apply $U_k(-\beta_l)$, that is, reverse the sign of the imaginary mixing coefficient from Section 2.2. Letting $c_\beta=\cos\beta_l$ and $s_\beta=\sin\beta_l$, we obtain

$$
\begin{pmatrix}\psi'_j\\\psi'_{j'}\end{pmatrix}=\begin{pmatrix}c_\beta&i s_\beta\\i s_\beta&c_\beta\end{pmatrix}\begin{pmatrix}\psi_j\\\psi_{j'}\end{pmatrix},\qquad \begin{pmatrix}\lambda'_j\\\lambda'_{j'}\end{pmatrix}=\begin{pmatrix}c_\beta&i s_\beta\\i s_\beta&c_\beta\end{pmatrix}\begin{pmatrix}\lambda_j\\\lambda_{j'}\end{pmatrix}.
$$

Thus, evaluating the gradient contribution and performing backward evolution of both vectors require the same four complex amplitudes. First, the gradient contribution is computed; then both inverse transformations are performed using the original amplitude values.

### Why the gradient can be evaluated during inverse mixing

In the formula for the derivative with respect to $\beta_l$, all contributions are defined in terms of the states after the full mixing layer. This raises a question: can we compute the contribution of the first mask, perform its inverse mixing, and only then compute the contribution of the next mask?

Suppose we have already applied the inverse transformation $U_h^\dagger$ to both vectors. The contribution of any mask $m_k$ is then given by

$$
\langle\lambda'|X_k|\psi'\rangle=\langle\lambda|U_hX_kU_h^\dagger|\psi\rangle.
$$

All operators $X_k$ commute pairwise, so $U_hX_kU_h^\dagger=X_k$. Therefore,

$$
\boxed{\langle\lambda'|X_k|\psi'\rangle=\langle\lambda|X_k|\psi\rangle.}
$$

In other words, inverse mixing with one mask does not change the total contribution of another mask to the derivative. We can therefore compute the contribution of each mask sequentially, immediately before applying its inverse operation. All contributions are summed into a single derivative with respect to $\beta_l$, since all $N$ operations in a given layer share the same angle.

This property holds within a mixing layer. The evaluation of an arbitrary mask's contribution cannot be moved across a phase operator, because $H_C$ and $X_k$ do not commute in general.

## 3.7. Gradient evaluation within an XOR closure

Section 2.5 showed that for any selected set of operations $A$, the entire state vector is partitioned into independent groups of amplitudes. In adjoint differentiation, we apply the same partition to both vectors.

For example, for four qubits and masks 4 and 7, one group contains the global indices $(0,4,7,3)$. Load the amplitudes $z_t=\psi_{j(a,t)}$ and $\eta_t=\lambda_{j(a,t)}$ into local storage:

| Local index $t$ | Global index $j$ | Quantum amplitude | Adjoint amplitude |
| --- | --- | --- | --- |
| 00 | 0 | $z_0=\psi_0$ | $\eta_0=\lambda_0$ |
| 01 | 4 | $z_1=\psi_4$ | $\eta_1=\lambda_4$ |
| 10 | 7 | $z_2=\psi_7$ | $\eta_2=\lambda_7$ |
| 11 | 3 | $z_3=\psi_3$ | $\eta_3=\lambda_3$ |

In the local indexing system, global masks 4 and 7 correspond to masks 1 and 2. For the first mask, we mix pairs $(0,1)$ and $(2,3)$; for the second, pairs $(0,2)$ and $(1,3)$. Each pair contributes to the gradient and is simultaneously used to reconstruct the preceding amplitudes of both vectors.

In general, for a group of $q$ independent masks, use the local index $t=0,\ldots,2^q-1$. As in Section 2.6, the partner index for operation $l$ is $t'=t\oplus2^l$. The local contribution to the derivative is then

$$
\boxed{g_{t,t'}=2\operatorname{Im}(\eta_t^*z_{t'}+\eta_{t'}^*z_t).}
$$

Pseudocode for one backward pass over XOR closures for independent masks within a single layer:

```text
parallel for each group a:
    base = g(a)
    for t = 0, ..., 2^q-1:
        z[t]   = psi[base XOR closure[t]]
        eta[t] = lambda[base XOR closure[t]]

    grad_local = 0
    for l = 0, ..., q-1:
        for t = 0, ..., 2^q-1 with bit l equal to 0:
            partner = t XOR (1 << l)
            u = z[t];   v = z[partner]
            a0 = eta[t]; a1 = eta[partner]

            grad_local += 2 * Im(conj(a0)*v + conj(a1)*u)

            z[t]       = c_beta*u  + i*s_beta*v
            z[partner] = c_beta*v  + i*s_beta*u
            eta[t]       = c_beta*a0 + i*s_beta*a1
            eta[partner] = c_beta*a1 + i*s_beta*a0

    for t = 0, ..., 2^q-1:
        psi[base XOR closure[t]]    = z[t]
        lambda[base XOR closure[t]] = eta[t]

    reduce_sum_into_grad_beta(grad_local)
```

With this approach, each amplitude of both vectors is loaded and written back once per pass, regardless of the number of fused operations. Intermediate results can be stored in registers or shared memory, and local scalar contributions are summed using a parallel reduction. If all $N$ masks are fused, the final dependent mask is processed separately within the same closure using the rule from Section 2.6.

The diagonal phase transformation can also be performed within any XOR closure together with the evaluation of the derivative with respect to $\gamma$. Therefore, with a suitable ordering of groups in adjacent layers, they can be fused with the inverse phase transformation while preserving the original order of noncommuting operators.

For $N=2$, both masks coincide: their contributions must either be counted twice, or the combined operator with angle $2\beta_l$ must be used together with the corresponding factor from the chain rule. For $N=1$, the Max-Cut problem is trivial, and the standard mixer in the symmetric space produces only a global phase.

### Normalization in the software implementation

Both vectors preserve global symmetry because $H_C$, $H_M$, and all evolution operators commute with the global inversion operator. Thus, $2^{N-1}$ amplitudes are also sufficient for the adjoint vector.

Sections 2 and 3 use a normalized reduced vector. In the current code, `QAOA_closed_gpu.py` from the archive `QAOA_GPU_best(2).zip` stores exactly one half of the full vector, whose initial amplitudes are $1/\sqrt{2^N}$. The norm of this quantum vector is $1/\sqrt{2}$. In the code, the expectation value is multiplied by 2, and the factor of 2 in the gradient formulas is replaced by 4. This compensates for the different normalization and does not change the method.

## 3.8. Computational and space complexity

The forward pass of QAOA with depth $p$ requires $p$ phase transformations and $p$ mixing layers. Each mixing layer contains $N$ operations on $2^{N-1}$ amplitudes. Therefore, the arithmetic complexity of the forward pass is $O(pN2^{N-1})$.

Adjoint differentiation additionally performs backward evolution of two vectors and sums the contributions to the derivatives. Reversing the first phase operator after obtaining the last derivative is optional. All additional computations have the same asymptotic complexity, so

$$
\boxed{T_{\mathrm{adj}}=O(pN2^{N-1}).}
$$

Compare the method with central finite differences. For an individual parameter $\theta_a$, the derivative is approximated by

$$
\frac{\partial F}{\partial\theta_a}\approx\frac{F(\vec{\theta}+\varepsilon\mathbf{e}_a)-F(\vec{\theta}-\varepsilon\mathbf{e}_a)}{2\varepsilon},
$$

where $\vec{\theta}$ is the vector of variational parameters, $\mathbf{e}_a$ is the unit vector corresponding to the parameter, and $\varepsilon$ is the perturbation magnitude.

For all $2p$ parameters, $4p$ forward evolutions are required if each objective function value is computed from scratch. If the value of $F$ at the original point is also required, one additional evolution is needed. For one-sided differences, $2p+1$ forward evolutions are sufficient, including the original point. Therefore, for both variants,

$$
T_{\mathrm{FD}}=O(p^2N2^{N-1}).
$$

Finite differences can be evaluated sequentially by reusing a single state array. Adjoint differentiation requires two arrays but does not repeat the forward pass for each parameter.

| Method | Arithmetic complexity | Number of stored state vectors |
| --- | --- | --- |
| Central finite differences (sequential) | $O(p^2N2^{N-1})$ | 1 |
| Adjoint differentiation with stored intermediate states | $O(pN2^{N-1})$ | $O(p)$ |
| Adjoint differentiation with backward reconstruction | $O(pN2^{N-1})$ | 2 |

The energy vector, common to all methods, is excluded from the table. Using XOR closures does not change the asymptotic arithmetic complexity. The advantage of closures is the reduction in repeated accesses to GPU global memory.

## 3.9. Limitations of adjoint differentiation

### An additional exponentially growing array in global memory

The main drawback of the method when simulating large problems is the need to store two complex vectors simultaneously. Let $b$ be the size of one complex amplitude in bytes, and let $b_E$ be the size of one element of the energy vector. When the Hamiltonian is stored and evolution is performed in-place, the main global memory requirement is

$$
\boxed{M_{\mathrm{adj}}=(2b+b_E)2^{N-1},\qquad M_{\mathrm{FD}}=(b+b_E)2^{N-1}.}
$$

In particular, for `complex64` ($b=8$) and `float32` ($b_E=4$):

$$
M_{\mathrm{adj}}=20\cdot2^{N-1}\ \text{bytes},\qquad M_{\mathrm{FD}}=12\cdot2^{N-1}\ \text{bytes}.
$$

Adjoint differentiation requires 66.7% more main memory than sequential finite differences. In other words, switching to finite differences reduces the main memory requirement by 40%.

| Number of qubits $N$ | Hamiltonian (GiB) | One state vector (GiB) | Adjoint (GiB) | Finite differences (GiB) |
| --- | --- | --- | --- | --- |
| 26 | 0.125 | 0.25 | 0.625 | 0.375 |
| 27 | 0.25 | 0.5 | 1.25 | 0.75 |
| 28 | 0.5 | 1 | 2.5 | 1.5 |
| 29 | 1 | 2 | 5 | 3 |
| 30 | 2 | 4 | 10 | 6 |
| 31 | 4 | 8 | 20 | 12 |

For example, with 8 GiB of VRAM, the main arrays of adjoint differentiation for $N=30$ no longer fit on the GPU, whereas sequential finite differences require 6 GiB. With 4 GiB, a similar situation arises for $N=29$ (5 GiB versus 3 GiB).

Thus, reducing the number of arrays can potentially increase the size of the simulated problem by one qubit in these cases. This is not a universal increase: the exact limit depends on the available memory. The calculation excludes the CUDA context, temporary arrays, partial reduction buffers, computational plans, and allocator reserves. When processing multiple parameter sets in batches, the memory required for the states also grows with the batch size.

### Increased register pressure and memory traffic

During forward evolution, a closure of rank $r$ requires storing $2^r$ complex amplitudes. During the backward evolution of adjoint differentiation, the same number of amplitudes of the adjoint vector must also be stored simultaneously.

Using the notation of Section 2.7, we obtain the following condition for the case in which a closure is stored in the registers of one CUDA thread:

$$
2b_R2^r+R_{\mathrm{aux}}\leq R.
$$

Consequently, provided that enough registers are available, the upper bound on the rank is

$$
\boxed{r_{\max}^{\mathrm{adj}}=\left\lfloor\log_2\left(\frac{R-R_{\mathrm{aux}}}{2b_R}\right)\right\rfloor.}
$$

| Closure rank $r$ | Amplitudes in each vector | Forward-pass registers (`complex64`) | Backward-pass registers (`complex64`) |
| --- | --- | --- | --- |
| 3 | 8 | 16 | 32 |
| 4 | 16 | 32 | 64 |
| 5 | 32 | 64 | 128 |
| 6 | 64 | 128 | 256 |

The table accounts only for registers used to store amplitudes. With a limit of 255 registers per thread, a rank-6 closure can theoretically fit in registers during the forward pass, but cannot fit entirely within a single thread's registers during the backward pass. For the same register budget for amplitudes, the maximum feasible rank decreases by one. In practice, the number of auxiliary registers also differs between the forward and backward passes.

Reducing the closure size may increase the number of passes through global memory. Even with the same closure size, the backward pass requires reading and writing two vectors instead of one. For one complete nonterminal pass, the logical amplitude traffic is

$$
D_{\mathrm{forward}}=2b\,2^{N-1},\qquad D_{\mathrm{reverse}}=4b\,2^{N-1}.
$$

If closures are distributed across threads, the limitations of individual threads can be alleviated using inter-thread communication and shared memory. However, this does not eliminate the need to store two vectors in global memory. The actual performance impact of these factors depends on the GPU architecture, computational plan, caching, and reductions.

### Numerical accuracy

Adjoint differentiation computes an analytical derivative and does not require choosing a parameter perturbation magnitude. However, backward reconstruction of states is exact only in exact arithmetic. When amplitudes are stored in `complex64`, sequential application of forward and inverse operators introduces rounding errors that may accumulate with circuit depth.

Finite differences do not require backward reconstruction but have their own limitation. For central differences applied to a sufficiently smooth function, the error has two main sources:

$$
\mathrm{Error}(\varepsilon)=O(\varepsilon^2)+O(\delta_F/\varepsilon),
$$

where $\delta_F$ is the characteristic absolute error in the numerical evaluation of the objective function. An excessively large perturbation leads to approximation error, whereas an excessively small perturbation amplifies errors in the evaluation of two nearby values of $F$. Accumulating the energy in `float64` reduces summation errors but does not eliminate errors in the evolution itself when using `complex64`.

### Choice of method

When sufficient GPU memory is available and the circuit depth increases, adjoint differentiation can substantially reduce the number of repeated evolutions. At small QAOA depths, however, the advantage may be less pronounced: for example, at $p=1$, central finite differences require four forward evolutions to compute the gradient, whereas adjoint differentiation requires one forward evolution and backward evolution of two vectors, together with the evaluation of the derivatives. This is a comparison of evolution counts, not measured execution times.

If the second vector does not fit in VRAM, sequential finite differences allow the existing forward simulator to be used without increasing the main memory requirement. The perturbation magnitude must be selected and the accuracy of the derivatives verified. Another option is to offload some data to CPU RAM, but this requires additional data transfers between the CPU and GPU.

For standard single-layer Max-Cut QAOA, the expectation value can also be computed analytically without constructing the full state vector. This is a separate specialized approach that does not replace simulation at arbitrary depth or the computation of the final state itself.

Thus, adjoint differentiation eliminates the dependence of the number of stored quantum vectors on the QAOA depth and makes it possible to compute all derivatives in a single backward pass. It does not, however, eliminate the exponential dependence of memory on the number of qubits. In the architecture considered here, its main limitation is the need for a second complex array and the corresponding increase in local data during inverse mixing. The choice between adjoint differentiation and finite differences should take into account the problem size, circuit depth, available VRAM, and required gradient accuracy. The estimates presented here are theoretical; determining the execution-time crossover requires a separate benchmark.

from time import perf_counter

import networkx as nx
import numpy as np
from numba import njit, prange, get_num_threads


@njit(cache=True, parallel=True)
def parallel_local_corrections(W, block_bits):
    n = W.shape[0] - 1
    E = np.empty(1 << n, dtype=np.float32)
    width = 1 << block_bits

    for a in prange(E.size // width):
        base = a * width
        energy = np.empty(block_bits + 1, dtype=np.float64)
        q = np.empty((block_bits + 1, block_bits), dtype=np.float64)

        root = 0.0
        for i in range(n + 1):
            for j in range(i):
                if ((base >> i) ^ (base >> j)) & 1:
                    root -= W[i, j]
        energy[block_bits] = root
        E[base] = root

        for k in range(block_bits):
            correction = 0.0
            for i in range(n + 1):
                correction += W[k, i] if (base >> i) & 1 else -W[k, i]
            q[block_bits, k] = correction

        for j in range(1, width):
            t = j | width
            k = 0
            while (t & 1) == 0:
                k += 1
                t >>= 1
            t >>= 1
            h = k + 1
            while (t & 1) == 0:
                h += 1
                t >>= 1

            energy[k] = energy[h] + q[h, k]
            E[base + j] = energy[k]
            for i in range(k):
                q[k, i] = q[h, i] + 2.0 * W[k, i]

    return E


@njit(inline='always')
def _mix_pair(state, a, b, c, s):
    u, v = state[a], state[b]
    state[a] = np.complex64(complex(c*u.real + s*v.imag, c*u.imag - s*v.real))
    state[b] = np.complex64(complex(c*v.real + s*u.imag, c*v.imag - s*u.real))


def _evolve(state, H, angles, n_nodes):
    depth = angles.size // 2
    half = state.size // 2

    for k in range(depth):
        gamma = angles[k]
        for j in prange(state.size):
            theta = -gamma * H[j]
            c, s = np.cos(theta), np.sin(theta)
            z = state[j]
            state[j] = np.complex64(complex(c*z.real - s*z.imag, s*z.real + c*z.imag))

        c, s = np.cos(angles[depth + k]), np.sin(angles[depth + k])
        if half == 0:
            state[0] *= np.complex64(complex(c, -s))

        for j in prange(half):
            _mix_pair(state, j, state.size - 1 - j, c, s)

        for bit in range(n_nodes - 2, -1, -1):
            mask = 1 << bit
            for j in prange(half):
                a = ((j >> bit) << (bit + 1)) | (j & (mask - 1))
                _mix_pair(state, a, a | mask, c, s)


_evolve_serial = njit(cache=True, fastmath={'contract'})(_evolve)
_evolve_parallel = njit(parallel=True, fastmath={'contract'})(_evolve)


class QAOA:
    def __init__(self, graph):
        self.graph = nx.Graph(graph)
        self.n_nodes = self.graph.number_of_nodes()
        self.size = 1 << (self.n_nodes - 1)
        self.init_state = np.float32(1 / np.sqrt(2.0 * self.size))
        self._hamiltonian_preset()

        self._evolve = _evolve_serial if self.size < (1 << 15) else _evolve_parallel
        self._evolve(np.ones(2, dtype=np.complex64), np.zeros(2, dtype=np.float32),
                     np.zeros(2, dtype=np.float32), 2)

    def _hamiltonian_preset(self):
        W = nx.to_numpy_array(self.graph, dtype=np.float64)[::-1, ::-1].copy()
        np.fill_diagonal(W, 0)
        n = self.n_nodes - 1
        block_bits = min(n, max(10, n - (4 * get_num_threads() - 1).bit_length()))
        self.hamiltonian = parallel_local_corrections(W, block_bits)

    def forward(self, angles):
        angles = np.asarray(angles, dtype=np.float32)
        state = np.full(self.size, self.init_state, dtype=np.complex64)

        start = perf_counter()
        self._evolve(state, self.hamiltonian, angles, self.n_nodes)
        elapsed = perf_counter() - start

        return state, elapsed

from time import perf_counter
import numpy as np
import networkx as nx


class QAOA:
    
    def __init__(self, graph):
        self.graph = nx.Graph(graph)
        self.n_nodes = self.graph.number_of_nodes()
        self.init_state = np.full(1 << (self.n_nodes - 1),
                                  1 / np.sqrt(2 ** self.n_nodes), dtype=np.complex64)
        self._hamiltonian_preset()
        self._mix_operator_preset()

    def _hamiltonian_preset(self):
        total_states = 1 << (self.n_nodes - 1)
        adj = nx.adjacency_matrix(self.graph)
        self.hamiltonian = np.zeros(total_states)
        batch_size = min(1000, total_states)

        for i in range(0, total_states, batch_size):
            end_idx = min(i + batch_size, total_states)
            batch_states = 2 * ((np.arange(i, end_idx)[:, None]
                                 >> np.arange(self.n_nodes - 1, -1, -1)) & 1) - 1
            temp = batch_states @ adj
            batch_energies = -0.5 * np.einsum('ij,ij->i', temp, batch_states)
            self.hamiltonian[i:end_idx] = batch_energies

        self.hamiltonian = (-1 * (self.hamiltonian + 0.5 * np.sum(adj)) / 2).astype(np.float32)

    def _mix_operator_preset(self):
        total_states = 1 << (self.n_nodes - 1)
        indices = np.arange(total_states)
        self.mix_operator = np.empty((self.n_nodes, total_states), dtype=indices.dtype)
        self.mix_operator[0] = indices ^ (total_states - 1)
        for j in range(1, self.n_nodes):
            self.mix_operator[j] = indices ^ (1 << (self.n_nodes - j - 1))

    def forward(self, angles):
        """Return (reduced state vector, execution time in seconds).

        angles = [gamma_1,...,gamma_p,beta_1,...,beta_p].
        Only the evolution loop is timed, excluding all presets and initial-state copying.

        The original normalization is preserved: sum(abs(state)**2) = 1/2.
        """
        angles = np.asarray(angles, dtype=np.float32)
        depth = angles.size // 2
        gamma = angles[:depth]
        beta = angles[depth:]
        state = np.copy(self.init_state)

        start = perf_counter()

        for k in range(depth):
            vector = np.exp(np.complex64(-1j) * gamma[k] * self.hamiltonian) * state
            cos_beta, sin_beta = np.cos(beta[k]), np.sin(beta[k])
            for j in range(self.n_nodes):
                vector = vector * cos_beta - np.complex64(1j) * vector[self.mix_operator[j]] * sin_beta
            state = vector

        elapsed = perf_counter() - start
        return state, elapsed

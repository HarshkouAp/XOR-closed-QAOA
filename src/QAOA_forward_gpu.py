import networkx as nx
import numpy as np
import cupy as cp


CUDA_SOURCE = r'''
typedef float R;
struct C { R x, y; };
__device__ __forceinline__ unsigned long long qaoa_physical_index(unsigned long long x) {
    return x;
}

__device__ __forceinline__ C rot(C a, C b, R c, R s) {
    C z;
    z.x = fmaf(c, a.x, -s * b.y);
    z.y = fmaf(c, a.y,  s * b.x);
    return z;
}

__device__ __forceinline__ C ph(C z, R a) {
    R s, c;
    sincosf(a, &s, &c);
    C r;
    r.x = fmaf(z.x, c, -z.y * s);
    r.y = fmaf(z.x, s,  z.y * c);
    return r;
}

extern "C" __global__ void build_h_closed(
    R* H, unsigned long long N, const int* u, const int* v,
    const double* w, int E) {
    for (unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         i < N; i += (unsigned long long)blockDim.x * gridDim.x) {
        double h = 0.0;
        for (int e = 0; e < E; ++e)
            if (((i >> u[e]) ^ (i >> v[e])) & 1ULL) h -= w[e];
        H[i] = (R)h;
    }
}

__device__ __forceinline__ unsigned long long map_index_canonical(
    unsigned int l, unsigned long long bx, int kind, int start, int unit,
    int rank, int vbits, int pbits, int tile_log) {

    if (kind == 0) {
        return (bx << tile_log) | (unsigned long long)l;
    }

    const unsigned int cmask = vbits ? ((1u << vbits) - 1u) : 0u;
    const unsigned int col = vbits ? (l & cmask) : 0u;
    unsigned int tmp = l >> vbits;

    if (kind == 1) {
        const unsigned int rmask = (1u << unit) - 1u;
        const unsigned int row = tmp & rmask;
        const unsigned int rep = tmp >> unit;
        const int lf_bits = start - vbits;
        const unsigned long long lf_mask = lf_bits ? ((1ULL << lf_bits) - 1ULL) : 0ULL;
        const unsigned long long lf = bx & lf_mask;
        const unsigned long long up = bx >> lf_bits;
        return (unsigned long long)col |
               (lf << vbits) |
               ((unsigned long long)row << start) |
               ((unsigned long long)rep << (start + unit)) |
               (up << (start + unit + pbits));
    }

    const unsigned int rmask = unit ? ((1u << unit) - 1u) : 0u;
    const unsigned int row = unit ? (tmp & rmask) : 0u;
    const unsigned int branch = tmp >> unit;
    const int ext_bits = start - vbits;
    const unsigned long long ext_mask = (1ULL << ext_bits) - 1ULL;
    const unsigned long long e = bx;
    const unsigned long long ec = ext_mask ^ e;
    if (!branch) {
        return (unsigned long long)col |
               (e << vbits) |
               ((unsigned long long)row << start);
    }
    return (unsigned long long)(cmask ^ col) |
           (ec << vbits) |
           ((unsigned long long)(rmask ^ row) << start);
}

__device__ __forceinline__ unsigned long long map_index(
    unsigned int l, unsigned long long bx, int kind, int start, int unit,
    int rank, int vbits, int pbits, int tile_log) {
    return qaoa_physical_index(map_index_canonical(l,bx,kind,start,unit,rank,vbits,pbits,tile_log));
}

__device__ __forceinline__ unsigned int pair_a(unsigned int p, int bit) {
    const unsigned int low_mask = bit ? ((1u << bit) - 1u) : 0u;
    return (p & low_mask) | ((p >> bit) << (bit + 1));
}

__device__ __forceinline__ void apply_group_one(
    C* sh, int T, int rank, int vbits, R c, R s) {
    for (int stage = 0; stage < rank; ++stage) {
        const int bit = vbits + stage;
        const unsigned int bmask = 1u << bit;
        for (unsigned int p = threadIdx.x; p < (unsigned int)(T >> 1); p += blockDim.x) {
            const unsigned int a = pair_a(p, bit);
            const unsigned int b = a | bmask;
            C u = sh[a], v = sh[b];
            sh[a] = rot(u, v, c, s);
            sh[b] = rot(v, u, c, s);
        }
        __syncthreads();
    }
}

extern "C" __global__ void shared_forward(
    C* x, const R* H, const R* angles,
    int kind, int start, int unit, int rank, int vbits, int pbits, int tile_log,
    int left, int gamma, int right) {
    extern __shared__ C sh[];
    const int T = 1 << tile_log;
    for (unsigned int t = threadIdx.x; t < (unsigned int)T; t += blockDim.x)
        sh[t] = x[map_index(t, blockIdx.x, kind, start, unit, rank, vbits, pbits, tile_log)];
    __syncthreads();
    if (left >= 0) {
        R s, c; sincosf(-angles[left], &s, &c);
        apply_group_one(sh, T, rank, vbits, c, s);
    }
    if (gamma >= 0) {
        for (unsigned int t = threadIdx.x; t < (unsigned int)T; t += blockDim.x) {
            auto idx = map_index(t, blockIdx.x, kind, start, unit, rank, vbits, pbits, tile_log);
            sh[t] = ph(sh[t], -angles[gamma] * H[idx]);
        }
        __syncthreads();
    }
    if (right >= 0) {
        R s, c; sincosf(-angles[right], &s, &c);
        apply_group_one(sh, T, rank, vbits, c, s);
    }
    for (unsigned int t = threadIdx.x; t < (unsigned int)T; t += blockDim.x)
        x[map_index(t, blockIdx.x, kind, start, unit, rank, vbits, pbits, tile_log)] = sh[t];
}

template<int BIT, int END, int B, int I>
struct RegStages {
    __device__ __forceinline__ static void run(C (&z)[I], C* sh, R c, R s) {
        if (BIT < 5) {
            #pragma unroll
            for (int j = 0; j < I; ++j) {
                C u = z[j];
                C v = {__shfl_xor_sync(0xffffffffu, u.x, 1 << BIT),
                       __shfl_xor_sync(0xffffffffu, u.y, 1 << BIT)};
                z[j] = rot(u, v, c, s);
            }
        } else if ((1 << BIT) >= B) {
            const int delta = (1 << BIT) / B;
            #pragma unroll
            for (int j = 0; j < I; ++j) if ((j & delta) == 0) {
                C u = z[j], v = z[j ^ delta];
                z[j] = rot(u, v, c, s);
                z[j ^ delta] = rot(v, u, c, s);
            }
        } else {
            #pragma unroll
            for (int j = 0; j < I; ++j) sh[threadIdx.x + j * B] = z[j];
            __syncthreads();
            #pragma unroll
            for (int j = 0; j < I; ++j)
                z[j] = rot(z[j], sh[(threadIdx.x ^ (1 << BIT)) + j * B], c, s);
            __syncthreads();
        }
        RegStages<BIT + 1, END, B, I>::run(z, sh, c, s);
    }
};
template<int END, int B, int I>
struct RegStages<END, END, B, I> {
    __device__ __forceinline__ static void run(C (&)[I], C*, R, R) {}
};

template<int KIND, int START, int UNIT, int RANK, int V, int P, int TL, int B>
__global__ __launch_bounds__(B) void register_forward(
    C* x, const R* H, const R* angles, int left, int gamma, int right) {
    extern __shared__ C sh[];
    const int I = (1 << TL) / B;
    C z[I];
    #pragma unroll
    for (int j = 0; j < I; ++j) {
        auto idx = map_index(threadIdx.x + j * B, blockIdx.x, KIND, START, UNIT, RANK, V, P, TL);
        z[j] = x[idx];
    }
    if (left >= 0) {
        R s, c; sincosf(-angles[left], &s, &c);
        RegStages<V, V + RANK, B, I>::run(z, sh, c, s);
    }
    if (gamma >= 0) {
        #pragma unroll
        for (int j = 0; j < I; ++j) {
            auto idx = map_index(threadIdx.x + j * B, blockIdx.x, KIND, START, UNIT, RANK, V, P, TL);
            z[j] = ph(z[j], -angles[gamma] * H[idx]);
        }
    }
    if (right >= 0) {
        R s, c; sincosf(-angles[right], &s, &c);
        RegStages<V, V + RANK, B, I>::run(z, sh, c, s);
    }
    #pragma unroll
    for (int j = 0; j < I; ++j) {
        auto idx = map_index(threadIdx.x + j * B, blockIdx.x, KIND, START, UNIT, RANK, V, P, TL);
        x[idx] = z[j];
    }
}
'''


_GEOMETRY = ("kind", "start", "unit", "rank", "vbits", "pbits", "tile_log")


def _make_plan(n, tile_log, group_ranks=None, coalescing_bits=4):
    if group_ranks is None:
        first = tile_log
        remaining = n - first
        capacity = max(1, tile_log - coalescing_bits)
        count = (remaining + capacity - 1) // capacity
        q, r = divmod(remaining, count)
        group_ranks = (first,) + tuple(q + (i < r) for i in range(count))
    group_ranks = tuple(group_ranks)

    plan, start = [], 0
    for i, rank in enumerate(group_ranks):
        rank = int(rank)
        if i == 0:
            kind, unit, vbits = 0, rank, 0
            pbits = min(n - 1 - rank, tile_log - rank)
        elif i < len(group_ranks) - 1:
            kind, unit = 1, rank
            vbits = min(start, tile_log - rank)
            pbits = min(n - 1 - start - unit, tile_log - rank - vbits)
        else:
            kind, unit, pbits = 2, rank - 1, 0
            vbits = min(start - 1, tile_log - rank)
        tlog = rank + vbits + pbits
        plan.append(dict(kind=kind, start=start, unit=unit, rank=rank,
                         vbits=vbits, pbits=pbits, tile_log=tlog,
                         tile_size=1 << tlog, tiles=1 << (n - 1 - tlog)))
        start += unit
    return plan


def _schedule(depth, groups):
    order = list(range(groups))
    segments = [(order[0], -1, 0, depth)]
    for k in range(depth):
        segments.extend((g, depth + k, -1, -1) for g in order[1:-1])
        if k + 1 < depth:
            segments.append((order[-1], depth + k, k + 1, depth + k + 1))
            order.reverse()
        else:
            segments.append((order[-1], depth + k, -1, -1))
    return segments


def _permutation_code(order):
    terms = []
    i = 0
    while i < len(order):
        j = i + 1
        while j < len(order) and order[j] - j == order[i] - i:
            j += 1
        term = f"(x & {((1 << (j-i)) - 1) << i}ULL)"
        shift = order[i] - i
        if shift:
            term = f"({term} {'<<' if shift > 0 else '>>'} {abs(shift)})"
        terms.append(term)
        i = j
    return " | ".join(terms)


class QAOA:
    def __init__(self, graph, *, device=0, tile_log=None, group_ranks=None,
                 threads_per_block=256, coalescing_bits=4, bit_order=None,
                 kernel_impl="hybrid", fast_math=True):
        self.graph = nx.Graph(graph)
        self.n_nodes = self.graph.number_of_nodes()
        self.size = 1 << (self.n_nodes - 1)
        self.init_state = np.float32(1 / np.sqrt(2 * self.size))
        self.device = device
        self.bit_order = list(range(self.n_nodes - 1)) if bit_order is None else list(bit_order)
        self._options = ("--std=c++11",) + (("--use_fast_math",) if fast_math else ())
        self._source = CUDA_SOURCE.replace("return x;", "return " + _permutation_code(self.bit_order) + ";")

        with cp.cuda.Device(device):
            self._stream = cp.cuda.Stream(non_blocking=True)
            props = {k.decode() if isinstance(k, bytes) else k: v
                     for k, v in cp.cuda.runtime.getDeviceProperties(device).items()}
            self._default_shared = props["sharedMemPerBlock"]
            self._max_shared = max(self._default_shared, props.get("sharedMemPerBlockOptin", 0))
            self._max_threads = props["maxThreadsPerBlock"]
            self.tile_log = tile_log if tile_log is not None else min(
                12, self.n_nodes - 1, (self._max_shared // 8).bit_length() - 1)
            self.plan = _make_plan(self.n_nodes, self.tile_log, group_ranks, coalescing_bits)
            self._module = cp.RawModule(code=self._source, options=self._options)
            self._hamiltonian_preset()
            self._mix_operator_preset(threads_per_block, kernel_impl)
            self._stream.synchronize()

    def _hamiltonian_preset(self):
        positions = {node: self.n_nodes - 1 - i for i, node in enumerate(self.graph.nodes)}
        edges = [(positions[u], positions[v], float(d.get("weight", 1)))
                 for u, v, d in self.graph.edges(data=True) if u != v]
        with self._stream:
            u = cp.asarray([e[0] for e in edges], dtype=cp.int32)
            v = cp.asarray([e[1] for e in edges], dtype=cp.int32)
            w = cp.asarray([e[2] for e in edges], dtype=cp.float64)
            self.hamiltonian = cp.empty(self.size, dtype=cp.float32)
            kernel = self._module.get_function("build_h_closed")
            kernel((min(65535, (self.size + 255) // 256),), (256,),
                   (self.hamiltonian, np.uint64(self.size), u, v, w, np.int32(len(edges))))
            self._stream.synchronize()

    def _mix_operator_preset(self, threads, impl):
        specs = []
        for g in self.plan:
            b = min(threads, max(32, g["tile_size"]), self._max_threads)
            geometry = tuple(g[key] for key in _GEOMETRY)
            expression = None
            if impl != "shared" and b <= g["tile_size"] <= 16 * b:
                expression = "register_forward<" + ",".join(map(str, (*geometry, b))) + ">"
            specs.append((g, b, geometry, expression))

        expressions = list(dict.fromkeys(e for _, _, _, e in specs if e is not None))
        self._register_module = (cp.RawModule(code=self._source, options=self._options,
                                              name_expressions=expressions) if expressions else None)
        shared_kernel = self._module.get_function("shared_forward")
        self._kernels = []
        shared_max = 0

        for g, b, geometry, expression in specs:
            kernel = shared_kernel
            shared = 8 * g["tile_size"]
            mode = "shared"
            if expression is not None:
                reg = self._register_module.get_function(expression)
                attrs = reg.attributes
                crosses_warp = any(5 <= bit < b.bit_length() - 1
                                   for bit in range(g["vbits"], g["vbits"] + g["rank"]))
                reg_shared = shared if crosses_warp else 0
                if (not attrs["local_size_bytes"] and b <= attrs["max_threads_per_block"]
                        and reg_shared + attrs["shared_size_bytes"] <= self._max_shared):
                    kernel, shared, mode = reg, reg_shared, "register"
                    if shared + attrs["shared_size_bytes"] > self._default_shared:
                        kernel.max_dynamic_shared_size_bytes = shared

            if mode == "shared":
                if impl == "register":
                    raise RuntimeError("Register kernel unavailable for this tile")
                shared_max = max(shared_max, shared)

            attrs = kernel.attributes
            g.update(impl=mode, threads=b, shared_bytes=shared,
                     registers=int(attrs["num_regs"]), local_bytes=int(attrs["local_size_bytes"]))
            geometry_args = tuple(np.int32(x) for x in geometry) if mode == "shared" else ()
            self._kernels.append((kernel, (g["tiles"],), (b,), shared, geometry_args))

        if shared_max and shared_max + shared_kernel.attributes["shared_size_bytes"] > self._default_shared:
            shared_kernel.max_dynamic_shared_size_bytes = shared_max

    def forward(self, angles):
        angles = np.asarray(angles, dtype=np.float32)
        depth = angles.size // 2
        with cp.cuda.Device(self.device), self._stream:
            state = cp.full(self.size, self.init_state, dtype=cp.complex64)
            parameters = cp.asarray(angles)
            launches = []
            for group, left, gamma, right in _schedule(depth, len(self.plan)):
                kernel, grid, block, shared, geometry = self._kernels[group]
                args = (state, self.hamiltonian, parameters, *geometry,
                        np.int32(left), np.int32(gamma), np.int32(right))
                launches.append((kernel, grid, block, args, shared))
            start, end = cp.cuda.Event(), cp.cuda.Event()
            self._stream.synchronize()

            start.record(self._stream)
            for kernel, grid, block, args, shared in launches:
                kernel(grid, block, args, shared_mem=shared, stream=self._stream)
            end.record(self._stream)
            end.synchronize()
            elapsed = cp.cuda.get_elapsed_time(start, end) / 1000.0

            return state.get(stream=self._stream), elapsed

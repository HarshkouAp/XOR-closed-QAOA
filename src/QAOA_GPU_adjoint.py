import time

import networkx as nx
import numpy as np
import cupy as cp

CUDA_SOURCE = r'''
typedef float R;
struct C { R x, y; };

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
    return map_index_canonical(l,bx,kind,start,unit,rank,vbits,pbits,tile_log);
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

__device__ __forceinline__ double warp_sum(double x) {
    for (int d = 16; d; d >>= 1)
        x += __shfl_down_sync(0xffffffffu, x, d);
    return x;
}

__device__ __forceinline__ double block_sum(double x) {
    __shared__ double sums[32];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    x = warp_sum(x);
    if (lane == 0) sums[warp] = x;
    __syncthreads();
    if (warp == 0) x = warp_sum(lane < (blockDim.x >> 5) ? sums[lane] : 0.0);
    return x;
}

__device__ __forceinline__ double energy(C z, R h) {
    const double re = z.x, im = z.y;
    return 2.0 * (double)h * (re * re + im * im);
}

extern "C" __global__ void shared_forward(
    C* x, const R* H, const R* angles,
    int kind, int start, int unit, int rank, int vbits, int pbits, int tile_log,
    int left, int gamma, int right, R initial, int init, int finish, double* partials) {
    extern __shared__ C sh[];
    const int T = 1 << tile_log;
    for (unsigned int t = threadIdx.x; t < (unsigned int)T; t += blockDim.x)
        sh[t] = init ? C{initial, 0} : x[map_index(t, blockIdx.x, kind, start, unit, rank, vbits, pbits, tile_log)];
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
    double acc = 0.0;
    for (unsigned int t = threadIdx.x; t < (unsigned int)T; t += blockDim.x) {
        const auto idx = map_index(t, blockIdx.x, kind, start, unit, rank, vbits, pbits, tile_log);
        const C z = sh[t];
        if (finish != 1) x[idx] = z;
        if (finish) acc += energy(z, H[idx]);
    }
    if (finish) {
        acc = block_sum(acc);
        if (threadIdx.x == 0) partials[blockIdx.x] = acc;
    }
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
    C* x, const R* H, const R* angles, int left, int gamma, int right, R initial, int init, int finish, double* partials) {
    extern __shared__ C sh[];
    const int I = (1 << TL) / B;
    C z[I];
    #pragma unroll
    for (int j = 0; j < I; ++j) {
        auto idx = map_index(threadIdx.x + j * B, blockIdx.x, KIND, START, UNIT, RANK, V, P, TL);
        z[j] = init ? C{initial, 0} : x[idx];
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
    double acc = 0.0;
    #pragma unroll
    for (int j = 0; j < I; ++j) {
        const auto idx = map_index(threadIdx.x + j * B, blockIdx.x, KIND, START, UNIT, RANK, V, P, TL);
        if (finish != 1) x[idx] = z[j];
        if (finish) acc += energy(z[j], H[idx]);
    }
    if (finish) {
        acc = block_sum(acc);
        if (threadIdx.x == 0) partials[blockIdx.x] = acc;
    }
}

extern "C" __global__ void local_corrections(const double* W, int N, int p, float* E) {

    const unsigned long long a = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;

    double energy = 0.0;
    for (int u = 0; u < p; ++u) {
        if ((a >> u) & 1ULL) {
            for (int v = 0; v < N; ++v) {
                if (!((a >> v) & 1ULL))
                    energy -= W[(unsigned long long)u * N + v];
            }
        }
    }
    E[a] = energy;

    for (int k = p; k < N - 1; ++k) {
        const unsigned long long m = 1ULL << k;
        const unsigned long long count = 1ULL << (k - p);
        const unsigned long long row = (unsigned long long)k * N;

        double q = 0.0;
        for (int l = 0; l < N; ++l) {
            const double w = W[row + l];
            q += ((a >> l) & 1ULL) ? w : -w;
        }

        E[a + m] = E[a] + q;

        for (unsigned long long b = 1; b < count; ++b) {
            const unsigned long long gray = b ^ (b >> 1);
            const int l = __ffsll((long long)b) - 1;
            const double w = W[row + p + l];
            const double delta = w + w;
            q += ((gray >> l) & 1ULL) ? delta : -delta;

            const unsigned long long j = a + (gray << p);
            E[j + m] = E[j] + q;
        }
    }

}

extern "C" __global__ void finish_energy(const double* partials, double* out, int count) {
    double acc = 0.0;
    for (int i = threadIdx.x; i < count; i += blockDim.x) acc += partials[i];
    acc = block_sum(acc);
    if (threadIdx.x == 0) out[0] = acc;
}

__device__ __forceinline__ void write_partial(double val, double* partials) {
    val = block_sum(val);
    if (threadIdx.x == 0) partials[blockIdx.x] = val;
    __syncthreads();
}

extern "C" __global__ void accumulate_gradient(const double* partials, double* gradient,
    int count, int right, int gamma, int left) {
    const int col = blockIdx.y == 0 ? right : (blockIdx.y == 1 ? gamma : left);
    if (col < 0) return;
    const double* values = partials + (unsigned long long)blockIdx.y * count;
    double acc = 0.0;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x)
        acc += values[i];
    acc = block_sum(acc);
    if (threadIdx.x == 0) atomicAdd(gradient + col, acc);
}
__device__ __forceinline__ double inverse_group_grad(
    C* x, C* a, int T, int rank, int vbits, R c, R s) {
    double acc = 0.0;
    for (int stage=0; stage<rank; ++stage) {
        int bit=vbits+stage;
        for (unsigned int p=threadIdx.x; p<(unsigned int)(T>>1); p+=blockDim.x) {
            unsigned int i=pair_a(p,bit), j=i | (1u<<bit);
            C xi=x[i], xj=x[j], ai=a[i], aj=a[j];
            acc += 4.0*((double)ai.x*xj.y-(double)ai.y*xj.x
                       +(double)aj.x*xi.y-(double)aj.y*xi.x);
            x[i]=rot(xi,xj,c,s); x[j]=rot(xj,xi,c,s);
            a[i]=rot(ai,aj,c,s); a[j]=rot(aj,ai,c,s);
        }
        __syncthreads();
    }
    return acc;
}

extern "C" __global__ void shared_reverse(
    C* x, C* adj, const R* H, const R* angles,
    int kind, int start, int unit, int rank, int vbits, int pbits, int tile_log,
    int left, int gamma, int right, int init, int terminal, double* partials) {
    extern __shared__ C sh[];
    const int T = 1 << tile_log;
    C* sx = sh;
    C* sa = sh + T;
    for (unsigned int t = threadIdx.x; t < (unsigned int)T; t += blockDim.x) {
        auto idx = map_index(t, blockIdx.x, kind, start, unit, rank, vbits, pbits, tile_log);
        C z = x[idx];
        sx[t] = z;
        sa[t] = init ? C{H[idx] * z.x, H[idx] * z.y} : adj[idx];
    }
    __syncthreads();
    double gr = 0.0, gg = 0.0, gl = 0.0;
    if (right >= 0) {
        R s, c; sincosf(angles[right], &s, &c);
        gr = inverse_group_grad(sx, sa, T, rank, vbits, c, s);
    }
    if (gamma >= 0) {
        for (unsigned int t = threadIdx.x; t < (unsigned int)T; t += blockDim.x) {
            auto idx = map_index(t, blockIdx.x, kind, start, unit, rank, vbits, pbits, tile_log);
            R h = H[idx];
            C z = sx[t], a = sa[t];
            gg += 4.0 * (double)h * ((double)a.x * z.y - (double)a.y * z.x);
            if (!terminal) {
                sx[t] = ph(z, angles[gamma] * h);
                sa[t] = ph(a, angles[gamma] * h);
            }
        }
        __syncthreads();
    }
    if (left >= 0) {
        R s, c; sincosf(angles[left], &s, &c);
        gl = inverse_group_grad(sx, sa, T, rank, vbits, c, s);
    }
    if (!terminal) {
        for (unsigned int t = threadIdx.x; t < (unsigned int)T; t += blockDim.x) {
            auto idx = map_index(t, blockIdx.x, kind, start, unit, rank, vbits, pbits, tile_log);
            x[idx] = sx[t];
            adj[idx] = sa[t];
        }
    }
    if (right >= 0) write_partial(gr, partials);
    if (gamma >= 0) write_partial(gg, partials + gridDim.x);
    if (left >= 0) write_partial(gl, partials + 2ULL * gridDim.x);
}
template<int BIT, int END, int B, int I>
struct ReverseStages {
    __device__ __forceinline__ static void run(
        C (&x)[I], C (&a)[I], C* sx, R c, R s, double& grad) {
        if (BIT < 5) {
            #pragma unroll
            for (int j=0;j<I;++j) {
                C xi=x[j];
                C xp={__shfl_xor_sync(0xffffffffu,xi.x,1<<BIT),
                      __shfl_xor_sync(0xffffffffu,xi.y,1<<BIT)};
                {
                    C ai=a[j];
                    C ap={__shfl_xor_sync(0xffffffffu,ai.x,1<<BIT),
                          __shfl_xor_sync(0xffffffffu,ai.y,1<<BIT)};
                    grad += 4.0*((double)ai.x*xp.y-(double)ai.y*xp.x);
                    a[j]=rot(ai,ap,c,s);
                }
                x[j]=rot(xi,xp,c,s);
            }
        } else if ((1<<BIT) >= B) {
            const int delta=(1<<BIT)/B;
            #pragma unroll
            for (int j=0;j<I;++j) if ((j & delta)==0) {
                C xi=x[j], xj=x[j ^ delta];
                {
                    C ai=a[j], aj=a[j ^ delta];
                    grad += 4.0*((double)ai.x*xj.y-(double)ai.y*xj.x
                               +(double)aj.x*xi.y-(double)aj.y*xi.x);
                    a[j]=rot(ai,aj,c,s); a[j ^ delta]=rot(aj,ai,c,s);
                }
                x[j]=rot(xi,xj,c,s); x[j ^ delta]=rot(xj,xi,c,s);
            }
        } else {

            C* sa=sx+I*B;
            #pragma unroll
            for(int j=0;j<I;++j) {
                sx[threadIdx.x+j*B]=x[j];
                sa[threadIdx.x+j*B]=a[j];
            }
            __syncthreads();
            #pragma unroll
            for(int j=0;j<I;++j) {
                const int other=(threadIdx.x ^ (1<<BIT))+j*B;
                C xi=x[j], xp=sx[other];
                {
                    C ai=a[j], ap=sa[other];
                    grad += 4.0*((double)ai.x*xp.y-(double)ai.y*xp.x);
                    a[j]=rot(ai,ap,c,s);
                }
                x[j]=rot(xi,xp,c,s);
            }
            __syncthreads();
        }
        ReverseStages<BIT+1,END,B,I>::run(x,a,sx,c,s,grad);
    }
};
template<int END,int B,int I>
struct ReverseStages<END,END,B,I> {
    __device__ __forceinline__ static void run(
        C (&)[I], C (&)[I], C*, R, R, double&) {}
};

template<int KIND, int START, int UNIT, int RANK, int V, int P, int TL, int B>
__global__ __launch_bounds__(B) void register_reverse(
    C* x, C* adj, const R* H, const R* angles,
    int left, int gamma, int right, int init, int terminal, double* partials) {
    extern __shared__ C sh[];
    const int I = (1 << TL) / B;
    C z[I], a[I];
    #pragma unroll
    for (int j = 0; j < I; ++j) {
        auto idx = map_index(threadIdx.x + j * B, blockIdx.x, KIND, START, UNIT, RANK, V, P, TL);
        z[j] = x[idx];
        a[j] = init ? C{H[idx] * z[j].x, H[idx] * z[j].y} : adj[idx];
    }
    double gr = 0.0, gg = 0.0, gl = 0.0;
    if (right >= 0) {
        R s, c; sincosf(angles[right], &s, &c);
        ReverseStages<V, V + RANK, B, I>::run(z, a, sh, c, s, gr);
    }
    if (gamma >= 0) {
        #pragma unroll
        for (int j = 0; j < I; ++j) {
            auto idx = map_index(threadIdx.x + j * B, blockIdx.x, KIND, START, UNIT, RANK, V, P, TL);
            R h = H[idx];
            gg += 4.0 * (double)h * ((double)a[j].x * z[j].y - (double)a[j].y * z[j].x);
            if (!terminal) {
                z[j] = ph(z[j], angles[gamma] * h);
                a[j] = ph(a[j], angles[gamma] * h);
            }
        }
    }
    if (left >= 0) {
        R s, c; sincosf(angles[left], &s, &c);
        ReverseStages<V, V + RANK, B, I>::run(z, a, sh, c, s, gl);
    }
    if (!terminal) {
        #pragma unroll
        for (int j = 0; j < I; ++j) {
            auto idx = map_index(threadIdx.x + j * B, blockIdx.x, KIND, START, UNIT, RANK, V, P, TL);
            x[idx] = z[j];
            adj[idx] = a[j];
        }
    }
    if (right >= 0) write_partial(gr, partials);
    if (gamma >= 0) write_partial(gg, partials + gridDim.x);
    if (left >= 0) write_partial(gl, partials + 2ULL * gridDim.x);
}
extern "C" __global__ void adam_update(double* angles, double* m, double* v,
    const double* grad, int* step, int n, double lr, double beta1, double beta2, double eps) {
    __shared__ double corr1, corr2;
    if (threadIdx.x == 0) {
        const int t = ++step[0];
        corr1 = 1.0 - pow(beta1, (double)t);
        corr2 = 1.0 - pow(beta2, (double)t);
    }
    __syncthreads();
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const double g = grad[i];
        m[i] = beta1 * m[i] + (1.0 - beta1) * g;
        v[i] = beta2 * v[i] + (1.0 - beta2) * g * g;
        angles[i] -= lr * (m[i] / corr1) / (sqrt(v[i] / corr2) + eps);
    }
}

extern "C" __global__ void cast_angles(const double* angles, R* out, int n) {
    for (int i = threadIdx.x; i < n; i += blockDim.x) out[i] = (R)angles[i];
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

class QAOA:
    def __init__(self, graph, n_layers, max_iter=300, *, learning_rate=0.05,
                 beta1=0.9, beta2=0.999, eps=1e-8, device=0,
                 P=14, tile_log=None, group_ranks=None, threads_per_block=256,
                 coalescing_bits=4):
        self.graph = nx.Graph(graph)
        self.n_nodes = self.graph.number_of_nodes()
        self.n_layers = n_layers
        self.max_iter = max_iter
        self.size = 1 << (self.n_nodes - 1)
        self.n_params = 2 * n_layers
        self.init_state = np.float32(1 / np.sqrt(2 * self.size))
        self.device = device
        self._adam_args = tuple(map(np.float64, (learning_rate, beta1, beta2, eps)))

        with cp.cuda.Device(device):
            self._stream = cp.cuda.Stream(non_blocking=True)
            with self._stream:
                props = {k.decode() if isinstance(k, bytes) else k: v
                         for k, v in cp.cuda.runtime.getDeviceProperties(device).items()}
                self.tile_log = tile_log if tile_log is not None else min(
                    12, self.n_nodes - 1, ((max(props['sharedMemPerBlock'], props.get('sharedMemPerBlockOptin', 0)) - 256) // 16).bit_length() - 1)
                self.plan = _make_plan(self.n_nodes, self.tile_log, group_ranks, coalescing_bits)
                self._mix_operator_preset(props, threads_per_block)
                self._hamiltonian_preset(P)
                self.state = cp.empty(self.size, dtype=cp.complex64)
                self._angles = cp.empty(self.n_params, dtype=cp.float64)
                self._params = cp.empty(self.n_params, dtype=cp.float32)
                self._adjoint = cp.empty_like(self.state)
                self._gradient = cp.empty(self.n_params, dtype=cp.float64)
                self._m = cp.empty_like(self._angles)
                self._v = cp.empty_like(self._angles)
                self._step = cp.empty(1, dtype=cp.int32)
                self._energy = cp.empty(1, dtype=cp.float64)
                self._schedule = _schedule(n_layers, len(self.plan))
                self._partial_count = self.plan[self._schedule[-1][0]]['tiles']
                self._partials = cp.empty(3 * max(g['tiles'] for g in self.plan), dtype=cp.float64)
                self._gradient_forward = self._launch_plan(self._params, self._energy, 0)
                self._gradient_reverse = self._reverse_plan()
                self._energy_launches = self._launch_plan(self._params, self._energy, 1)
                self._state_launches = self._launch_plan(self._params, self._energy, 2)
            self._stream.synchronize()

    def _hamiltonian_preset(self, P):
        W = nx.to_numpy_array(self.graph, nodelist=list(self.graph.nodes)[::-1],
                              dtype=np.float64, weight='weight')
        np.fill_diagonal(W, 0.0)
        W = cp.asarray(W)
        p = min(P, self.n_nodes - 1)
        self.hamiltonian = cp.empty(self.size, dtype=cp.float32)
        block = min(128, 1 << p)
        self._module.get_function('local_corrections')(
            ((1 << p) // block,), (block,),
            (W, np.int32(self.n_nodes), np.int32(p), self.hamiltonian))
        self._stream.synchronize()

    def _mix_operator_preset(self, props, threads):
        default_shared = props['sharedMemPerBlock']
        max_shared = max(default_shared, props.get('sharedMemPerBlockOptin', 0))
        specs = []
        for g in self.plan:
            b = min(threads, max(32, g['tile_size']), props['maxThreadsPerBlock'])
            geometry = tuple(g[key] for key in _GEOMETRY)
            suffix = '<' + ','.join(map(str, (*geometry, b))) + '>'
            specs.append((g, b, geometry, suffix))
        expressions = list(dict.fromkeys('register_' + direction + suffix
            for g, b, _, suffix in specs if b <= g['tile_size'] <= 16 * b
            for direction in ('forward', 'reverse')))
        self._module = cp.RawModule(code=CUDA_SOURCE, options=('--std=c++11',),
                                    name_expressions=expressions)
        self._kernels = self._select_kernels(specs, 'forward', 8, default_shared, max_shared)
        self._reverse_kernels = self._select_kernels(specs, 'reverse', 16, default_shared, max_shared)
        self._finish_energy = self._module.get_function('finish_energy')
        self._accumulate_gradient = self._module.get_function('accumulate_gradient')
        self._adam_update = self._module.get_function('adam_update')
        self._cast_angles = self._module.get_function('cast_angles')

    def _select_kernels(self, specs, direction, width, default_shared, max_shared):
        shared_kernel = self._module.get_function('shared_' + direction)
        kernels = []
        shared_max = 0
        for g, b, geometry, suffix in specs:
            kernel = shared_kernel
            shared = width * g['tile_size']
            geometry_args = tuple(map(np.int32, geometry))
            if b <= g['tile_size'] <= 16 * b:
                reg = self._module.get_function('register_' + direction + suffix)
                attrs = reg.attributes
                crosses_warp = any(5 <= bit < b.bit_length() - 1
                                   for bit in range(g['vbits'], g['vbits'] + g['rank']))
                reg_shared = shared if crosses_warp else 0
                if (not attrs['local_size_bytes'] and b <= attrs['max_threads_per_block']
                        and reg_shared + attrs['shared_size_bytes'] <= max_shared):
                    kernel, shared, geometry_args = reg, reg_shared, ()
            if kernel is shared_kernel:
                shared_max = max(shared_max, shared)
            elif shared + kernel.attributes['shared_size_bytes'] > default_shared:
                kernel.max_dynamic_shared_size_bytes = shared
            kernels.append((kernel, (g['tiles'],), (b,), shared, geometry_args))
        if shared_max and shared_max + shared_kernel.attributes['shared_size_bytes'] > default_shared:
            shared_kernel.max_dynamic_shared_size_bytes = shared_max
        return kernels

    def _launch_plan(self, parameters, out, finish):
        launches = []
        last = len(self._schedule) - 1
        for i, (group, left, gamma, right) in enumerate(self._schedule):
            kernel, grid, block, shared, geometry = self._kernels[group]
            args = (self.state, self.hamiltonian, parameters, *geometry,
                    np.int32(left), np.int32(gamma), np.int32(right), self.init_state,
                    np.int32(i == 0), np.int32(finish * (i == last)), self._partials)
            launches.append((kernel, grid, block, args, shared))
        if finish:
            launches.append((self._finish_energy, (1,), (256,),
                             (self._partials, out, np.int32(self._partial_count)), 0))
        return launches

    def _forward(self, launches):
        for kernel, grid, block, args, shared in launches:
            kernel(grid, block, args, shared_mem=shared, stream=self._stream)

    def _reverse_plan(self):
        launches = []
        last = len(self._schedule) - 1
        for i, (group, left, gamma, right) in enumerate(reversed(self._schedule)):
            kernel, grid, block, shared, geometry = self._reverse_kernels[group]
            args = (self.state, self._adjoint, self.hamiltonian, self._params, *geometry,
                    np.int32(left), np.int32(gamma), np.int32(right), np.int32(i == 0),
                    np.int32(i == last), self._partials)
            launches.append((kernel, grid, block, args, shared))
            blocks = min(256, (grid[0] + 255) // 256)
            args = (self._partials, self._gradient, np.int32(grid[0]),
                    np.int32(right), np.int32(gamma), np.int32(left))
            launches.append((self._accumulate_gradient, (blocks, 3), (256,), args, 0))
        return launches

    def _adjoint_gradient(self):
        self._gradient.fill(0)
        self._cast_angles((1,), (128,), (self._angles, self._params, np.int32(self.n_params)))
        self._forward(self._gradient_forward)
        self._forward(self._gradient_reverse)

    def _adam_step(self):
        self._adjoint_gradient()
        self._adam_update((1,), (128,), (self._angles, self._m, self._v, self._gradient,
                                        self._step, np.int32(self.n_params), *self._adam_args))

    def energy(self, angles):
        with cp.cuda.Device(self.device), self._stream:
            self._params.set(np.ascontiguousarray(angles, dtype=np.float32), stream=self._stream)
            self._forward(self._energy_launches)
            return float(self._energy.get(stream=self._stream)[0])

    def gradient(self, angles):
        with cp.cuda.Device(self.device), self._stream:
            self._angles.set(np.ascontiguousarray(angles, dtype=np.float64), stream=self._stream)
            self._adjoint_gradient()
            return self._gradient.get(stream=self._stream)

    def forward(self, angles):
        with cp.cuda.Device(self.device), self._stream:
            self._params.set(np.ascontiguousarray(angles, dtype=np.float32), stream=self._stream)
            self._forward(self._state_launches)
            self.expectation = float(self._energy.get(stream=self._stream)[0])
            return self.state

    def solve(self, init_params=None):
        with cp.cuda.Device(self.device), self._stream:
            angles = np.ones(self.n_params) if init_params is None else np.ascontiguousarray(init_params, dtype=np.float64)
            self._angles.set(angles, stream=self._stream)
            self._m.fill(0)
            self._v.fill(0)
            self._step.fill(0)
            self._stream.synchronize()
            start = time.perf_counter()
            if self.max_iter:
                self._adam_step()
                self._stream.synchronize()
            if self.max_iter > 1:
                self._stream.begin_capture()
                self._adam_step()
                graph = self._stream.end_capture()
                for _ in range(self.max_iter - 1):
                    graph.launch(stream=self._stream)
            self._cast_angles((1,), (128,), (self._angles, self._params, np.int32(self.n_params)))
            self._forward(self._state_launches)
            self.optimal_angles = self._angles.get(stream=self._stream)
            self.expectation = float(self._energy.get(stream=self._stream)[0])
            self.q_energy = -self.expectation
            self.q_time = time.perf_counter() - start
            self.iterations = self.max_iter
            return self.optimal_angles

import numpy as np
import cupy as cp
from functools import lru_cache

# W — плотная симметричная матрица смежности с нулевой диагональю.
# Все функции возвращают -Cut (cupy.ndarray), как CPU-версия.
# Вершина 0 — младший бит; старший бит фиксирован в нуле.
# Поддерживаются np.float32 и np.float64. W может уже находиться на GPU.
# Предполагаются N >= 1, groups >= 1, P >= 0 и batch_size >= 1.


# CUDA-ядро: один поток вычисляет одну новую энергию.
# Все G частичных поправок суммируются без промежуточного вектора q.
_grouped_kernel = cp.ElementwiseKernel(
    'T old, raw T tables, int32 G, int32 r, int32 extra',
    'T result',
    r'''
    T value = old;
    int shift = 0;
    unsigned long long offset = 0;

    for (int g = 0; g < G; ++g) {
        const int width = r + (g < extra);
        const unsigned long long length = 1ULL << width;
        const unsigned long long jg = (i >> shift) & (length - 1);
        value += tables[offset + jg];
        offset += length;
        shift += width;
    }
    result = value;
    ''',
    'maxcut_grouped_corrections',
)


# CUDA-ядро: поток a владеет всеми состояниями j = a + 2**p * b.
# Начальная энергия, поправки и все оставшиеся удвоения вычисляются
# внутри одного ядра. Между потоками нет зависимостей по данным.
_local_kernel = cp.ElementwiseKernel(
    'raw T W, int32 N, int32 p',
    'raw T E',
    r'''
    const unsigned long long a = i;

    // Начальная энергия -Cut(a). Считаем каждое ребро разреза один раз:
    // от вершины с битом 1 к вершине с битом 0.
    T energy = T(0);
    for (int u = 0; u < p; ++u) {
        if ((a >> u) & 1ULL) {
            for (int v = 0; v < N; ++v) {
                if (!((a >> v) & 1ULL))
                    energy -= W[(unsigned long long)u * N + v];
            }
        }
    }
    E[a] = energy;

    // Внешние удвоения: младшие p битов остаются неизменными.
    for (int k = p; k < N - 1; ++k) {
        const unsigned long long m = 1ULL << k;
        const unsigned long long count = 1ULL << (k - p);
        const unsigned long long row = (unsigned long long)k * N;

        // Начальная поправка для -Cut: q = -sum_i W[k,i] * S[a,i].
        // Никаких дополнительных массивов d и A не требуется.
        T q = T(0);
        for (int l = 0; l < N; ++l) {
            const T w = W[row + l];
            q += ((a >> l) & 1ULL) ? w : -w;
        }

        E[a + m] = E[a] + q;

        // Локальный обход по коду Грея: одно изменение бита за шаг.
        // Поправка обновляется на месте, без промежуточного массива.
        for (unsigned long long b = 1; b < count; ++b) {
            const unsigned long long gray = b ^ (b >> 1);
            const int l = __ffsll((long long)b) - 1;
            const T w = W[row + p + l];
            const T delta = w + w;
            q += ((gray >> l) & 1ULL) ? delta : -delta;

            const unsigned long long j = a + (gray << p);
            E[j + m] = E[j] + q;
        }
    }
    ''',
    'maxcut_local_corrections',
)


def tensor_contraction(W, batch_size=1000, dtype=np.float64):
    """Пакетная тензорная свёртка (cuBLAS + CuPy)."""
    W = cp.asarray(W, dtype=dtype, order='C')
    N = W.shape[0]
    E = cp.empty(1 << (N - 1), dtype=dtype)
    bits = cp.arange(N)
    constant = W.sum()

    for start in range(0, E.size, batch_size):
        stop = min(start + batch_size, E.size)
        j = cp.arange(start, stop)
        S = (1 - 2 * ((j[:, None] >> bits) & 1)).astype(dtype)
        E[start:stop] = (cp.einsum('ij,ij->i', S @ W, S) - constant) * 0.25

    return E


def recursive_doubling(W, dtype=np.float64):
    """Двойное рекурсивное удвоение (in-place)."""
    W = cp.asarray(W, dtype=dtype, order='C')
    N = W.shape[0]
    d = -W.sum(axis=1)
    A = 2 * W
    E = cp.empty(1 << (N - 1), dtype=dtype)
    E[0] = 0

    for k in range(N - 1):
        m = 1 << k
        q = E[m:2*m]  # Свободная половина выходного массива.
        q[:1] = d[k:k+1]

        for l in range(k):
            s = 1 << l
            cp.add(q[:s], A[k, l], out=q[s:2*s])

        cp.add(E[:m], q, out=q)

    return E


def grouped_corrections(W, groups=2, dtype=np.float64):
    """Разбиение на наборы и суммирование в одном CUDA-ядре на этап."""
    W = cp.asarray(W, dtype=dtype, order='C')
    N = W.shape[0]
    d = -W.sum(axis=1)
    A = 2 * W
    E = cp.empty(1 << (N - 1), dtype=dtype)
    E[0] = 0

    for k in range(N - 1):
        m = 1 << k
        G = max(1, min(groups, k))
        r, extra = divmod(k, G)
        # Таблицы всех наборов хранятся последовательно в одном массиве.
        tables = cp.empty((G + extra) * (1 << r), dtype=dtype)
        offset, shift = 0, 0

        for g in range(G):
            width = r + (g < extra)
            length = 1 << width
            T = tables[offset:offset+length]
            T[0] = d[k] if g == 0 else 0

            for l in range(width):
                s = 1 << l
                cp.add(T[:s], A[k, shift + l], out=T[s:2*s])

            offset += length
            shift += width

        _grouped_kernel(E[:m], tables, np.int32(G), np.int32(r),
                        np.int32(extra), E[m:2*m])

    return E


def local_corrections(W, P=14, dtype=np.float64, block_size=128):
    """Весь гамильтониан за один запуск CUDA-ядра, без барьеров."""
    W = cp.asarray(W, dtype=dtype, order='C')
    N = W.shape[0]
    p = min(P, N - 1)
    E = cp.empty(1 << (N - 1), dtype=dtype)

    _local_kernel(W, np.int32(N), np.int32(p), E,
                  size=1 << p, block_size=block_size)

    return E

@lru_cache(maxsize=None)
def _double_local_kernel(depth):
    """CUDA-ядро, специализированное по числу локальных битов.

    Генерируем вложенные циклы обхода дерева. Каждая энергия и поправка
    имеет статическое имя: динамически индексируемых локальных массивов нет.
    """
    lines = [
        'const unsigned long long a = i;',
        f'T e{depth} = T(0);',
        'for (int u = 0; u < p; ++u) {',
        '    if ((a >> u) & 1ULL) {',
        '        for (int v = 0; v < N; ++v) {',
        '            if (!((a >> v) & 1ULL))',
        f'                e{depth} -= W[(unsigned long long)u * N + v];',
        '        }',
        '    }',
        '}',
        f'unsigned long long j{depth} = a;',
    ]

    # Поправки корня: -sum_i W[k,i] * S[a,i].
    for k in range(depth):
        lines.append(f'T q{depth}_{k} = T(0);')
    lines.append('for (int v = 0; v < N; ++v) {')
    for k in range(depth):
        lines.append(
            f'    q{depth}_{k} += ((a >> v) & 1ULL) ? '
            f'W[(p + {k}) * N + v] : -W[(p + {k}) * N + v];'
        )
    lines.append('}')

    # На каждом уровне сначала ветвь 0, затем ветвь 1.
    # Родительские значения не изменяются; дочерние переиспользуются.
    for k in range(depth - 1, 0, -1):
        parent = k + 1
        lines.extend([
            f'T e{k} = e{parent};',
            f'unsigned long long j{k} = j{parent};',
        ])
        for l in range(k):
            lines.append(f'T q{k}_{l} = q{parent}_{l};')

        # Запрещаем полную развёртку дерева: размер исходного кода O(depth^2).
        lines.extend([
            '#pragma unroll 1',
            f'for (int branch{k} = 0; branch{k} < 2; ++branch{k}) {{',
            f'    if (branch{k}) {{',
            f'        e{k} += q{parent}_{k};',
            f'        j{k} += 1ULL << (p + {k});',
        ])
        for l in range(k):
            lines.append(
                f'        q{k}_{l} += T(2) * W[(p + {k}) * N + p + {l}];'
            )
        lines.append('    }')

    # Последнее удвоение: обе энергии сразу записываются в E.
    if depth:
        lines.extend([
            'E[j1] = e1;',
            'E[j1 + (1ULL << p)] = e1 + q1_0;',
        ])
    else:
        lines.append('E[a] = e0;')

    lines.extend('}' for _ in range(max(0, depth - 1)))

    return cp.ElementwiseKernel(
        'raw T W, int32 N, int32 p',
        'raw T E',
        '\n'.join(lines),
        f'maxcut_double_local_{depth}',
    )


def double_local_corrections(W, P=14, dtype=np.float64, block_size=128):
    """Локальное обновление энергий и поправок за один запуск CUDA-ядра."""
    W = cp.asarray(W, dtype=dtype, order='C')
    N = W.shape[0]
    p = min(P, N - 1)
    E = cp.empty(1 << (N - 1), dtype=dtype)

    kernel = _double_local_kernel(N - 1 - p)
    kernel(W, np.int32(N), np.int32(p), E,
           size=1 << p, block_size=block_size)

    return E


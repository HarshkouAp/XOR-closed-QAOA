import numpy as np
from numba import njit


def tensor_contraction(W, batch_size=1000, dtype=np.float64):
    """Пакетная тензорная свёртка."""
    W = np.asarray(W, dtype=dtype)
    N = W.shape[0]
    E = np.empty(1 << (N - 1), dtype=dtype)
    bits = np.arange(N)
    constant = W.sum()

    for start in range(0, E.size, batch_size):
        stop = min(start + batch_size, E.size)
        j = np.arange(start, stop)
        S = (1 - 2 * ((j[:, None] >> bits) & 1)).astype(dtype)
        E[start:stop] = (np.einsum('ij,ij->i', S @ W, S) - constant) * 0.25

    return E


def recursive_doubling(W, dtype=np.float64):
    """Двойное рекурсивное удвоение."""
    W = np.asarray(W, dtype=dtype)
    N = W.shape[0]
    d = -W.sum(axis=1)
    A = 2 * W
    E = np.empty(1 << (N - 1), dtype=dtype)
    E[0] = 0

    for k in range(N - 1):
        m = 1 << k
        q = E[m:2*m]
        q[0] = d[k]

        for l in range(k):
            s = 1 << l
            np.add(q[:s], A[k, l], out=q[s:2*s])

        np.add(E[:m], q, out=q)

    return E


@njit(cache=True)
def local_corrections(W, dtype=np.float64):
    """Локальное обновление поправок в порядке кода Грея (один поток CPU)."""
    W = np.asarray(W, dtype=dtype)
    N = W.shape[0]
    E = np.empty(1 << (N - 1), dtype=dtype)
    E[0] = 0

    for k in range(N - 1):
        m = 1 << k
        # FP64-аккумулятор уменьшает накопление ошибок при обходе Грея.
        q = 0.0
        for l in range(N):
            q -= W[k, l]
        E[m] = E[0] + q

        for b in range(1, m):
            j = b ^ (b >> 1)  # Индекс состояния в коде Грея.

            # Номер единственного изменившегося бита.
            l = 0
            t = b
            while (t & 1) == 0:
                l += 1
                t >>= 1

            # Поправка для -Cut: при инверсии 0 -> 1 прибавляем 2W[k,l].
            w = np.float64(W[k, l])
            delta = w + w
            q += delta if (j >> l) & 1 else -delta

            E[m + j] = E[j] + q

    return E

@njit(cache=True)
def double_local_corrections(W, dtype=np.float64):
    """Локальное обновление энергий и поправок (один поток CPU)."""
    W = np.asarray(W, dtype=dtype)
    N = W.shape[0]
    n = N - 1
    E = np.empty(1 << n, dtype=dtype)

    # Строка n соответствует корню дерева (состояние 0).
    # Строка k хранит энергию и поправки последнего состояния,
    # младший установленный бит которого равен k.
    # Для устойчивости накопления используем FP64.
    q = np.empty((n + 1, n), dtype=np.float64)
    energy = np.empty(n + 1, dtype=np.float64)
    energy[n] = 0.0
    E[0] = 0

    for k in range(n):
        q[n, k] = 0.0
        for i in range(N):
            q[n, k] -= W[k, i]

    # Обход дерева от старших битов к младшим, в порядке индексов.
    for j in range(1, E.size):
        # k — младший установленный бит j.
        # h — младший установленный бит родителя j ^ (1 << k).
        # Если родитель равен 0, h = n (строка корня).
        t = j | (1 << n)
        k = 0
        while (t & 1) == 0:
            t >>= 1
            k += 1
        t >>= 1
        h = k + 1
        while (t & 1) == 0:
            t >>= 1
            h += 1

        # Энергия дочернего состояния без чтения выходного массива.
        energy[k] = energy[h] + q[h, k]
        E[j] = energy[k]

        # Поправки нужны только для оставшихся младших битов.
        # Родительская строка сохраняется для следующих ветвей.
        for i in range(k):
            w = np.float64(W[k, i])
            q[k, i] = q[h, i] + (w + w)

    return E


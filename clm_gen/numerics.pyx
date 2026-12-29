# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True
"""Float64 reserve flows and the original Fractal hourly tau-reset accounting."""

from libc.math cimport sqrt, pow, INFINITY

# Fractal uses Python x**0.5; keep libm pow instead of substituting sqrt.
cdef volatile double half = .5
import numpy as np

cdef object Q96 = 1 << 96
cdef object py_round = round


cdef double aggregate_fee(object qp, object qa, object qb, double risky, double stable,
                          double decimals0, double decimals1, double pool_liquidity, double fees):
    cdef object amount0 = py_round(risky * decimals0)
    cdef object amount1 = py_round(stable * decimals1)
    cdef object raw, raw0, raw1
    if qp <= qa:
        raw = amount0 * ((qa * qb) >> 96) // (qb - qa)
    elif qp < qb:
        raw0 = amount0 * ((qp * qb) >> 96) // (qb - qp)
        raw1 = amount1 * Q96 // (qp - qa)
        raw = min(raw0, raw1)
    else:
        raw = amount1 * Q96 // (qb - qa)
    cdef double depth = raw
    cdef double denominator = pool_liquidity + depth
    return fees * (depth / denominator) if denominator != 0 else 0.


def tau_curves(const double[::1] prices, const double[::1] pool_liquidity, const double[::1] fees,
           taus, double balance, double rate, int spacing, int d0, int d1):
    cdef Py_ssize_t n = prices.shape[0], k, i
    cdef double[:, ::1] equity = np.empty((len(taus), n))
    cdef double p, root, pl, pu, root_l, root_u, liq, stable, risky, cash
    cdef double a, v, total, stable_mint, risky_mint, remaining, value, income
    cdef double ratio_l, ratio_u, decimal0 = 10.**d0, decimal1 = 10.**d1
    cdef double qscale = float(Q96)
    cdef object qa, qb
    cdef list qprices = [int(pow((prices[i] * decimal1) / decimal0, half) * qscale) for i in range(n)]
    for k in range(len(taus)):
        ratio_l = 1.0001**(-taus[k] * spacing)
        ratio_u = 1.0001**(taus[k] * spacing)
        cash, stable, risky, liq = balance, 0., 0., 0.
        pl = pu = root_l = root_u = 0.
        qa = qb = 0
        equity[k, 0] = balance
        for i in range(1, n):
            p = prices[i]
            if liq > 0:
                if p <= pl:
                    stable, risky = 0., liq * (1 / root_l - 1 / root_u)
                elif p < pu:
                    root = pow(p, half)
                    stable, risky = liq * (root - root_l), liq * (1 / root - 1 / root_u)
                else:
                    stable, risky = liq * (root_u - root_l), 0.
                income = 0.
                if pl < p < pu:
                    income = aggregate_fee(qprices[i], qa, qb, risky, stable, decimal0,
                                           decimal1, pool_liquidity[i], fees[i])
                cash += income
            if liq == 0 or p < pl or p > pu:
                if liq > 0:
                    value = risky * p * (1 - rate) if risky > 0 else 0.
                    cash += stable + value
                pl, pu = p * ratio_l, p * ratio_u
                root, root_l, root_u = pow(p, half), pow(pl, half), pow(pu, half)
                a = root - root_l
                v = (1 / root - 1 / root_u) * p
                total = a + v
                stable_mint = cash * a / total
                risky_mint = (cash * v / total / p) * (1 - rate)
                liq = min(stable_mint / a if stable_mint > 0 else INFINITY,
                          risky_mint / (1 / root - 1 / root_u) if risky_mint > 0 else INFINITY)
                if liq <= 0 or liq == INFINITY:
                    raise ValueError('Insufficient amounts to open position.')
                stable, risky = liq * a, liq * (1 / root - 1 / root_u)
                cash = stable_mint - stable
                remaining = risky_mint - risky
                if remaining > 0: cash += remaining * p * (1 - rate)
                qa = int(pow((pl * decimal1) / decimal0, half) * qscale)
                qb = int(pow((pu * decimal1) / decimal0, half) * qscale)
            equity[k, i] = stable + risky * p + cash
    return np.asarray(equity)


cdef class SumPlan:
    cdef int kind
    cdef SumPlan left, right
    cdef const Py_ssize_t[::1] indices, offsets


def sum_plan(plan):
    cdef SumPlan node = SumPlan()
    if plan is None:
        node.kind = 0
    elif plan[0] == 'add':
        node.kind = 1
        node.left, node.right = sum_plan(plan[1]), sum_plan(plan[2])
    elif plan[0] == 'serial':
        node.kind = 2
        node.indices = np.asarray(plan[1], dtype=np.intp)
    else:
        node.kind = 3
        parts = [*plan[1], plan[2]]
        node.offsets = np.r_[0, np.cumsum([len(part) for part in parts])].astype(np.intp)
        node.indices = np.concatenate(parts).astype(np.intp)
    return node


cdef double row_sum(SumPlan plan, double[::1] values) noexcept:
    cdef Py_ssize_t i, lane, start, stop
    cdef double total = 0.
    cdef double lanes[8]
    if plan.kind == 0:
        return 0.
    if plan.kind == 1:
        return row_sum(plan.left, values) + row_sum(plan.right, values)
    if plan.kind == 2:
        for i in range(plan.indices.shape[0]):
            total += values[plan.indices[i]]
        return total
    for lane in range(8):
        start, stop = plan.offsets[lane], plan.offsets[lane + 1]
        if start == stop:
            lanes[lane] = 0.
        else:
            lanes[lane] = values[plan.indices[start]]
            for i in range(start + 1, stop):
                lanes[lane] += values[plan.indices[i]]
    total = ((lanes[0] + lanes[1]) + (lanes[2] + lanes[3])) + ((lanes[4] + lanes[5]) + (lanes[6] + lanes[7]))
    for i in range(plan.offsets[8], plan.offsets[9]):
        total += values[plan.indices[i]]
    return total


def reserve_flows(const double[::1] prices, const double[::1] liquidity,
                  const double[::1] lower, const double[::1] upper,
                  const Py_ssize_t[::1] indices, SumPlan plan):
    cdef Py_ssize_t n = prices.shape[0] - 1, size = indices.shape[0], i, j, k
    cdef double[:, ::1] result = np.empty((n, 2))
    cdef double[::1] previous_x = np.empty(size), previous_y = np.empty(size)
    cdef double[::1] incoming_x = np.empty(size), incoming_y = np.empty(size)
    cdef double[::1] lo = np.empty(size), hi = np.empty(size)
    cdef double p, previous_price, price_root, root, x, y, dx, dy
    previous_price = prices[0]
    price_root = sqrt(previous_price)
    for j in range(size):
        k = indices[j]
        lo[j], hi[j] = sqrt(lower[k]), sqrt(upper[k])
        root = lo[j] if previous_price < lower[k] else hi[j] if previous_price > upper[k] else price_root
        previous_x[j] = liquidity[k] * (1 / root - 1 / hi[j])
        previous_y[j] = liquidity[k] * (root - lo[j])
    for i in range(n):
        p = prices[i + 1]
        price_root = sqrt(p)
        for j in range(size):
            k = indices[j]
            # At the same bucket endpoint both reserves are unchanged.
            if ((p <= lower[k] and previous_price <= lower[k])
                    or (p >= upper[k] and previous_price >= upper[k])):
                incoming_x[j], incoming_y[j] = 0., 0.
                continue
            root = lo[j] if p < lower[k] else hi[j] if p > upper[k] else price_root
            x, y = liquidity[k] * (1 / root - 1 / hi[j]), liquidity[k] * (root - lo[j])
            dx, dy = x - previous_x[j], y - previous_y[j]
            incoming_x[j] = dx if dx > 0 else 0.
            incoming_y[j] = dy if dy > 0 else 0.
            previous_x[j], previous_y[j] = x, y
        result[i, 0] = row_sum(plan, incoming_x)
        result[i, 1] = row_sum(plan, incoming_y)
        previous_price = p
    return np.asarray(result)

#!/usr/bin/env python3
"""
Standalone exact-integer verification script (`verify_alt.py`) for the S_10 disproof of
Pylyavskyy's Conjecture 6.2 (`conj:kl-extremality`, arXiv:2612.09181) in `PROOF.md`.

Zero external caches or local script imports; uses only Python stdlib + NumPy + Numba,
exact integer arithmetic throughout (zero floating-point operations).
"""
import time
from collections import deque
import numpy as np
from numba import njit


# ==============================================================================
# 1. Exact Permutation, RSK Shape, Star-Move, and Bruhat Primitives on S_n
# ==============================================================================

def fact_table(n: int) -> np.ndarray:
    f = np.ones(n, dtype=np.int64)
    for i in range(1, n):
        f[i] = f[i - 1] * i
    return f[::-1].copy()


@njit(cache=True)
def perm_to_id_nb(p: np.ndarray, fact: np.ndarray) -> int:
    n = len(p)
    used = 0
    idx = 0
    for i in range(n):
        x = int(p[i])
        below = 0
        for v in range(x):
            if not ((used >> v) & 1):
                below += 1
        idx += below * fact[i]
        used |= 1 << x
    return idx


@njit(cache=True)
def build_sn_tables_nb(n: int, fact: np.ndarray):
    N = 1
    for i in range(2, n + 1):
        N *= i
    perms = np.empty((N, n), dtype=np.int8)
    invs = np.empty((N, n), dtype=np.int8)
    lengths = np.empty(N, dtype=np.int8)
    dl = np.empty(N, dtype=np.int16)
    dr = np.empty(N, dtype=np.int16)

    for idx in range(N):
        rem = idx
        avail = (1 << n) - 1
        for i in range(n):
            f = fact[i]
            q = rem // f
            rem = rem % f
            cnt = 0
            chosen = 0
            for val in range(n):
                if (avail >> val) & 1:
                    if cnt == q:
                        chosen = val
                        break
                    cnt += 1
            perms[idx, i] = chosen
            invs[idx, chosen] = i
            avail &= ~(1 << chosen)

        inv_c = 0
        for i in range(n):
            pi = perms[idx, i]
            for j in range(i + 1, n):
                if pi > perms[idx, j]:
                    inv_c += 1
        lengths[idx] = inv_c

        rm = 0
        lm = 0
        for i in range(n - 1):
            if perms[idx, i] > perms[idx, i + 1]:
                rm |= 1 << i
            if invs[idx, i] > invs[idx, i + 1]:
                lm |= 1 << i
        dr[idx] = rm
        dl[idx] = lm

    # Right & left star tables on adjacent pairs (s_j, s_{j+1}), j in 0..n-3
    nst = n - 2
    rs = np.full((N, nst), -1, dtype=np.int32)
    ls = np.full((N, nst), -1, dtype=np.int32)
    buf = np.empty(n, dtype=np.int8)
    buf2 = np.empty(n, dtype=np.int8)

    for idx in range(N):
        rm = dr[idx]
        for j in range(nst):
            b0 = (rm >> j) & 1
            b1 = (rm >> (j + 1)) & 1
            if b0 != b1:
                for k in range(n):
                    buf[k] = perms[idx, k]
                a, b, c = buf[j], buf[j + 1], buf[j + 2]
                if (a < c < b) or (b < c < a):
                    buf[j], buf[j + 1] = buf[j + 1], buf[j]
                else:
                    buf[j + 1], buf[j + 2] = buf[j + 2], buf[j + 1]
                rs[idx, j] = perm_to_id_nb(buf, fact)

        lm = dl[idx]
        for j in range(nst):
            b0 = (lm >> j) & 1
            b1 = (lm >> (j + 1)) & 1
            if b0 != b1:
                for k in range(n):
                    buf[k] = invs[idx, k]
                a, b, c = buf[j], buf[j + 1], buf[j + 2]
                if (a < c < b) or (b < c < a):
                    buf[j], buf[j + 1] = buf[j + 1], buf[j]
                else:
                    buf[j + 1], buf[j + 2] = buf[j + 2], buf[j + 1]
                for k in range(n):
                    buf2[buf[k]] = k
                ls[idx, j] = perm_to_id_nb(buf2, fact)

    # RSK Robinson-Schensted insertion shapes
    shapes = np.zeros((N, n), dtype=np.int8)
    tab = np.empty((n, n), dtype=np.int8)
    row_len = np.empty(n, dtype=np.int8)
    for idx in range(N):
        nrows = 0
        for pos in range(n):
            x = perms[idx, pos]
            r = 0
            placed = False
            while r < nrows:
                rl = row_len[r]
                if x > tab[r, rl - 1]:
                    tab[r, rl] = x
                    row_len[r] = rl + 1
                    placed = True
                    break
                lo = 0
                hi = rl - 1
                while lo < hi:
                    mid = (lo + hi) >> 1
                    if tab[r, mid] > x:
                        hi = mid
                    else:
                        lo = mid + 1
                y = tab[r, lo]
                tab[r, lo] = x
                x = y
                r += 1
            if not placed:
                tab[nrows, 0] = x
                row_len[nrows] = 1
                nrows += 1
        for r in range(nrows):
            shapes[idx, r] = row_len[r]

    return perms, invs, lengths, dl, dr, ls, rs, shapes


def build_shape_dominance(shapes: np.ndarray):
    n = shapes.shape[1]
    powers = (n + 1) ** np.arange(n - 1, -1, -1, dtype=np.int64)
    keys = shapes.astype(np.int64) @ powers
    uniq_keys, sid = np.unique(keys, return_inverse=True)
    sid = sid.astype(np.int16)
    S = len(uniq_keys)
    uniq_sh = np.zeros((S, n), dtype=np.int8)
    for idx in range(len(shapes)):
        uniq_sh[sid[idx]] = shapes[idx]
    csum = np.cumsum(uniq_sh, axis=1)
    # Weak dominance (Pylyavskyy Theorem 3.11): sh(a) <= sh(b) iff sum_{r<=m} sh(a)_r <= sum_{r<=m} sh(b)_r for all m
    weak_dom = np.zeros((S, S), dtype=np.bool_)
    for i in range(S):
        for j in range(S):
            if np.all(csum[i] <= csum[j]):
                weak_dom[i, j] = True
    return sid, weak_dom


def build_descent_buckets(lengths: np.ndarray, dl: np.ndarray, dr: np.ndarray, n_gens: int):
    N = len(lengths)
    nb = 1 << (2 * n_gens)
    bkey = (dl.astype(np.int32) << n_gens) | dr.astype(np.int32)
    order = np.lexsort((lengths, bkey)).astype(np.int32)
    counts = np.bincount(bkey[order], minlength=nb)
    offsets = np.zeros(nb + 1, dtype=np.int32)
    offsets[1:] = np.cumsum(counts)
    return offsets, order


@njit(cache=True)
def bruhat_le_nb(pv: np.ndarray, pw: np.ndarray) -> bool:
    """Exact tableau criterion (Bjorner-Brenti Theorem 2.1.5):
    v <= w iff for all m in 1..n-1 and all r in 0..n-1,
    |{i <= r : v(i) >= m}| <= |{i <= r : w(i) >= m}|."""
    n = len(pv)
    for m in range(1, n):
        cv = 0
        cw = 0
        for r in range(n):
            if pv[r] >= m:
                cv += 1
            if pw[r] >= m:
                cw += 1
            if cv > cw:
                return False
    return True


def pstr(p: np.ndarray) -> str:
    return "".join(str(int(x) + 1) if int(x) < 9 else "a" for x in p)


def parse_perm(s: str, fact: np.ndarray) -> int:
    arr = np.array([int(c) - 1 if c.isdigit() else 9 for c in s], dtype=np.int8)
    return int(perm_to_id_nb(arr, fact))


def left_mul(x: int, s: int, perms: np.ndarray, invs: np.ndarray, fact: np.ndarray) -> int:
    q = perms[x].copy()
    p1, p2 = int(invs[x, s]), int(invs[x, s + 1])
    q[p1], q[p2] = q[p2], q[p1]
    return int(perm_to_id_nb(q, fact))


def right_mul(x: int, s: int, perms: np.ndarray, fact: np.ndarray) -> int:
    q = perms[x].copy()
    q[s], q[s + 1] = q[s + 1], q[s]
    return int(perm_to_id_nb(q, fact))


# ==============================================================================
# 2. Exact Recursive Kazhdan-Lusztig Polynomial Engine (Zero Floats)
# ==============================================================================

def make_kl_engine(perms, invs, lengths, dl, dr, fact):
    n_gens = perms.shape[1] - 1
    cache = {}

    def bruhat_covers_down(y: int):
        py = perms[y]
        n = len(py)
        out = []
        for i in range(n):
            yi = int(py[i])
            best = -1
            for j in range(i + 1, n):
                yj = int(py[j])
                if yj < yi and yj > best:
                    q = py.copy()
                    q[i], q[j] = yj, yi
                    out.append(int(perm_to_id_nb(q, fact)))
                    best = yj
        return out

    def kl_poly(x: int, y: int) -> tuple:
        if x == y:
            return (1,)
        d = int(lengths[y]) - int(lengths[x])
        if d <= 0:
            return ()
        if d <= 2:
            return (1,) if bruhat_le_nb(perms[x], perms[y]) else ()
        key = (x, y)
        if key in cache:
            return cache[key]
        if not bruhat_le_nb(perms[x], perms[y]):
            cache[key] = ()
            return ()
        # Extremal reduction: if s in D_L(y) \ D_L(x), P_{x, y} = P_{s x, y}
        diff_l = int(dl[y]) & ~int(dl[x])
        if diff_l:
            s = (diff_l & -diff_l).bit_length() - 1
            res = kl_poly(left_mul(x, s, perms, invs, fact), y)
            cache[key] = res
            return res
        diff_r = int(dr[y]) & ~int(dr[x])
        if diff_r:
            s = (diff_r & -diff_r).bit_length() - 1
            res = kl_poly(right_mul(x, s, perms, fact), y)
            cache[key] = res
            return res

        # Standard KL recursion: pick s in D_L(y) subseteq D_L(x), let w = s y < y
        s = (int(dl[y]) & -int(dl[y])).bit_length() - 1
        w = left_mul(y, s, perms, invs, fact)
        sx = left_mul(x, s, perms, invs, fact)  # sx < x since s in D_L(x)
        p_sx_w = kl_poly(sx, w)
        p_x_w = kl_poly(x, w)
        max_deg = (d - 1) // 2
        acc = [0] * (max_deg + 2)
        for idx, c in enumerate(p_sx_w):
            if idx <= max_deg:
                acc[idx] += c
        for idx, c in enumerate(p_x_w):
            if idx + 1 <= max_deg:
                acc[idx + 1] += c

        # Subtract sum_{x <= z < w, s in D_L(z)} mu(z, w) q^{(l(y)-l(z))/2} P_{x, z}(q)
        lw = int(lengths[w])
        lx = int(lengths[x])
        # Enumerate interval [x, w]
        interval = {w}
        q = deque([w])
        while q:
            u = q.popleft()
            if int(lengths[u]) <= lx:
                continue
            for dn in bruhat_covers_down(u):
                if dn not in interval and bruhat_le_nb(perms[x], perms[dn]):
                    interval.add(dn)
                    q.append(dn)

        for z in interval:
            if z == w:
                continue
            if not ((int(dl[z]) >> s) & 1):
                continue
            dzw = lw - int(lengths[z])
            if (dzw & 1) == 0:
                continue
            if dzw >= 3 and ((int(dl[w]) & ~int(dl[z])) != 0 or (int(dr[w]) & ~int(dr[z])) != 0):
                continue
            deg_zw = (dzw - 1) // 2
            p_zw = kl_poly(z, w)
            mu_zw = p_zw[deg_zw] if deg_zw < len(p_zw) else 0
            if mu_zw != 0:
                shift = (dzw + 1) // 2
                p_xz = kl_poly(x, z)
                for idx, c in enumerate(p_xz):
                    if idx + shift <= max_deg:
                        acc[idx + shift] -= mu_zw * c

        while acc and acc[-1] == 0:
            acc.pop()
        res = tuple(acc)
        assert all(c >= 0 for c in res), f"Negative KL coeff {res}"
        cache[key] = res
        return res

    def kl_mu(x: int, y: int) -> int:
        d = int(lengths[y]) - int(lengths[x])
        if d <= 0 or (d & 1) == 0:
            return 0
        if d == 1:
            return 1 if bruhat_le_nb(perms[x], perms[y]) else 0
        # Extremal descent property: for d >= 3, mu(x, y) = 0 unless D_L(y) <= D_L(x) and D_R(y) <= D_R(x)
        if (int(dl[y]) & ~int(dl[x])) != 0 or (int(dr[y]) & ~int(dr[x])) != 0:
            return 0
        p = kl_poly(x, y)
        deg = (d - 1) // 2
        return p[deg] if deg < len(p) else 0

    return kl_poly, kl_mu


# ==============================================================================
# 3. Exact Nil-Hecke Local Intersection Form Verification (Lemma 4)
# ==============================================================================

def verify_nilhecke_lemma4(perms8, lengths8, dl8, dr8, ls8, rs8, sid8, sdom8, fact8,
                           perms10, lengths10, fact10):
    def mul_r(p, i):
        q = list(p)
        q[i - 1], q[i] = q[i], q[i - 1]
        return tuple(q)

    def inv_len(p):
        return sum(1 for i in range(len(p)) for j in range(i + 1, len(p)) if p[i] > p[j])

    def greedy_rword(p):
        n = len(p)
        cur = p
        rev = []
        while inv_len(cur) > 0:
            for i in range(1, n):
                if cur[i - 1] > cur[i]:
                    rev.append(i)
                    cur = mul_r(cur, i)
                    break
        rev.reverse()
        return tuple(rev)

    def all_subexprs(n, word, target):
        m = len(word)
        tl = inv_len(target)
        hits = []
        def dfs(idx, cur, el, decl):
            rem = m - idx
            if abs(tl - inv_len(cur)) > rem:
                return
            if idx == m:
                if cur == target:
                    hits.append((tuple(el), tuple(decl)))
                return
            s = word[idx]
            nxt = mul_r(cur, s)
            up = cur[s - 1] < cur[s]
            dfs(idx + 1, cur, el + [0], decl + ["U0" if up else "D0"])
            dfs(idx + 1, nxt, el + [1], decl + ["U1" if up else "D1"])
        dfs(0, tuple(range(n)), [], [])
        return hits

    def poly_add(p1, p2):
        out = dict(p1)
        for k, v in p2.items():
            nv = out.get(k, 0) + v
            if nv:
                out[k] = nv
            else:
                out.pop(k, None)
        return out

    def poly_mul_alpha(p, i):
        out = {}
        for k, v in p.items():
            k1 = list(k); k1[i - 1] += 1; t1 = tuple(k1)
            out[t1] = out.get(t1, 0) + v
            if not out[t1]: out.pop(t1)
            k2 = list(k); k2[i] += 1; t2 = tuple(k2)
            out[t2] = out.get(t2, 0) - v
            if not out[t2]: out.pop(t2)
        return out

    def poly_demazure(p, i):
        a, b = i - 1, i
        out = {}
        for k, v in p.items():
            ea, eb = k[a], k[b]
            if ea > eb:
                for r in range(ea - eb):
                    nk = list(k); nk[a] = ea - 1 - r; nk[b] = eb + r
                    tk = tuple(nk)
                    out[tk] = out.get(tk, 0) + v
                    if not out[tk]: out.pop(tk)
            elif eb > ea:
                for r in range(eb - ea):
                    nk = list(k); nk[a] = eb - 1 - r; nk[b] = ea + r
                    tk = tuple(nk)
                    out[tk] = out.get(tk, 0) - v
                    if not out[tk]: out.pop(tk)
        return out

    def eval_nh_form(n, word, dec1, dec2, target):
        cur = {tuple(range(n)): {tuple([0] * n): 1}}
        for s, d1, d2 in reversed(list(zip(word, dec1, dec2))):
            if d1 == "U0" and d2 == "U0":
                cur = {w: poly_mul_alpha(c, s) for w, c in cur.items()}
            elif (d1 == "U0") ^ (d2 == "U0"):
                pass
            else:
                si = list(range(n)); si[s - 1], si[s] = si[s], si[s - 1]
                nxt = {}
                for w, c in cur.items():
                    dc = poly_demazure(c, s)
                    if dc:
                        nxt[w] = poly_add(nxt.get(w, {}), dc)
                        if not nxt[w]: nxt.pop(w, None)
                    sw = tuple(si[w[k]] for k in range(n))
                    if inv_len(sw) > inv_len(w):
                        sc = {}
                        for exp_k, val in c.items():
                            nk = tuple(exp_k[si[j]] for j in range(n))
                            sc[nk] = sc.get(nk, 0) + val
                        nxt[sw] = poly_add(nxt.get(sw, {}), sc)
                        if not nxt[sw]: nxt.pop(sw, None)
                cur = nxt
        return cur.get(target, {})

    v8 = tuple(int(c) - 1 for c in "43218765")
    w8 = tuple(int(c) - 1 for c in "78345612")
    rw8 = greedy_rword(w8)
    assert len(rw8) == 20
    subs8 = all_subexprs(8, rw8, v8)
    assert len(subs8) == 20
    defects8 = [sum(1 for d in dec if d == "U0") - sum(1 for d in dec if d == "D0") for _, dec in subs8]
    assert all(df >= 0 for df in defects8), f"Negative defect found: {defects8}"
    deg0_8 = [(e, dec) for (e, dec), df in zip(subs8, defects8) if df == 0]
    assert len(deg0_8) == 1 and "D1" not in deg0_8[0][1]
    assert eval_nh_form(8, rw8, deg0_8[0][1], deg0_8[0][1], v8) == {tuple([0] * 8): 2}

    dL = tuple(int(c) - 1 if c.isdigit() else 9 for c in "61245789a3")
    t_v = tuple(int(c) - 1 if c.isdigit() else 9 for c in "65421a9873")
    t_w = tuple(int(c) - 1 if c.isdigit() else 9 for c in "69a4578123")
    assert list(dL[1:9]) == sorted(dL[1:9]) and inv_len(dL) == 11
    # Verify exact coset factorization t_v = dL * phi(v8), t_w = dL * phi(w8)
    v8_emb = (0,) + tuple(x + 1 for x in v8) + (9,)
    w8_emb = (0,) + tuple(x + 1 for x in w8) + (9,)
    assert tuple(dL[v8_emb[k]] for k in range(10)) == t_v
    assert tuple(dL[w8_emb[k]] for k in range(10)) == t_w

    rw_full = greedy_rword(dL) + tuple(i + 1 for i in rw8)
    assert len(rw_full) == 31
    subs10 = all_subexprs(10, rw_full, t_v)
    assert len(subs10) == 20
    defects10 = [sum(1 for d in dec if d == "U0") - sum(1 for d in dec if d == "D0") for _, dec in subs10]
    assert sorted(defects10) == sorted(defects8) and all(df >= 0 for df in defects10)
    deg0_10 = [(e, dec) for (e, dec), df in zip(subs10, defects10) if df == 0]
    assert len(deg0_10) == 1 and "D1" not in deg0_10[0][1]
    assert eval_nh_form(10, rw_full, deg0_10[0][1], deg0_10[0][1], t_v) == {tuple([0] * 10): 2}

    # Independent verification in S_8 that ALL allowed star-surviving pairs of S_8
    # with Delta ell <= 7 are eliminated (in fact, the only 9 free orbits of S_8 have Delta ell = 8):
    N8 = len(lengths8)
    def allow8(a, b):
        if int(lengths8[b]) - int(lengths8[a]) < 2:
            return False
        if (int(dl8[b]) & ~int(dl8[a])) != 0 or (int(dr8[b]) & ~int(dr8[a])) != 0:
            return False
        if not sdom8[sid8[a], sid8[b]]:
            return False
        return bool(bruhat_le_nb(perms8[a], perms8[b]))

    # Check every z in the S_10 Bruhat interval (t_v, t_w):
    id_tv = int(perm_to_id_nb(np.array(t_v, dtype=np.int8), fact10))
    id_tw = int(perm_to_id_nb(np.array(t_w, dtype=np.int8), fact10))
    # Enumerate [t_v, t_w] in S_10 via downward covers
    seen10 = {id_tw}
    q = deque([id_tw])
    while q:
        u = q.popleft()
        pu = perms10[u]
        if int(lengths10[u]) <= int(lengths10[id_tv]):
            continue
        for i in range(10):
            ui = int(pu[i]); best = -1
            for j in range(i + 1, 10):
                uj = int(pu[j])
                if uj < ui and uj > best:
                    tmp = pu.copy(); tmp[i], tmp[j] = uj, ui
                    zz = int(perm_to_id_nb(tmp, fact10))
                    if zz not in seen10 and bruhat_le_nb(perms10[id_tv], perms10[zz]):
                        seen10.add(zz); q.append(zz)
                    best = uj
    assert id_tv in seen10
    # Verify every intermediate z in (t_v, t_w) has z(0)==5, z(9)==2 (lies in dL * H) and l(z)-l(t_v) in 1..7,
    # AND verify in S_8 that (v8, h) is eliminated by (Z0)-(Z2) in S_8!
    orb8_cache = {}
    zero8_cache = {}
    def zero8(a, b, depth=2):
        if not allow8(a, b):
            return True
        if (a, b) not in orb8_cache:
            vis = {(a, b)}; qq = deque([(a, b)]); orb = [(a, b)]; dead = False
            while qq and not dead:
                x, y = qq.popleft()
                for tbl in (ls8, rs8):
                    for s_i in range(6):
                        xs, ys = int(tbl[x, s_i]), int(tbl[y, s_i])
                        if xs != -1 and ys != -1 and (xs, ys) not in vis:
                            if not allow8(xs, ys):
                                dead = True; break
                            vis.add((xs, ys)); orb.append((xs, ys)); qq.append((xs, ys))
            res = None if dead else (min(orb), orb)
            for p in ([(a, b)] if dead else orb):
                orb8_cache[p] = res
        info = orb8_cache[(a, b)]
        if info is None:
            return True
        canon, orb = info
        if depth <= 0:
            return False
        if (canon, depth) in zero8_cache:
            return zero8_cache[(canon, depth)]
        for vp, wp in orb:
            for sd, mk in ((0, dl8), (1, dr8)):
                for s_i in range(7):
                    if not ((int(mk[wp]) >> s_i) & 1):
                        continue
                    swp = (
                        int(perm_to_id_nb(np.array([s_i + 1 if x == s_i else (s_i if x == s_i + 1 else x) for x in perms8[wp]], dtype=np.int8), fact8))
                        if sd == 0 else right_mul(wp, s_i, perms8, fact8)
                    )
                    if not bruhat_le_nb(perms8[vp], perms8[swp]):
                        svp = (
                            int(perm_to_id_nb(np.array([s_i + 1 if x == s_i else (s_i if x == s_i + 1 else x) for x in perms8[vp]], dtype=np.int8), fact8))
                            if sd == 0 else right_mul(vp, s_i, perms8, fact8)
                        )
                        if zero8(svp, swp, depth - 1):
                            zero8_cache[(canon, depth)] = True
                            return True
        zero8_cache[(canon, depth)] = False
        return False

    id_v8 = int(perm_to_id_nb(np.array(v8, dtype=np.int8), fact8))
    vals8 = sorted(t_v[1:9])
    mp8 = {x: i for i, x in enumerate(vals8)}
    for z in seen10:
        if z in (id_tv, id_tw):
            continue
        pz = perms10[z]
        assert int(pz[0]) == 5 and int(pz[9]) == 2
        dz = int(lengths10[z]) - int(lengths10[id_tv])
        assert 1 <= dz <= 7
        hz = np.array([mp8[int(x)] for x in pz[1:9]], dtype=np.int8)
        id_hz = int(perm_to_id_nb(hz, fact8))
        assert zero8(id_v8, id_hz, depth=2), f"Intermediate S_8 pair not zero: {pstr(hz)}"
    return id_tv, id_tw, seen10


# ==============================================================================
# 4. Main End-to-End Verification of Theorem 1 & Lemmas 2-5
# ==============================================================================

def main():
    t0 = time.time()
    print("[1/5] Building exact S_8 and S_10 Coxeter / RSK / star tables...")
    f8 = fact_table(8)
    perms8, invs8, lengths8, dl8, dr8, ls8, rs8, shapes8 = build_sn_tables_nb(8, f8)
    sid8, sdom8 = build_shape_dominance(shapes8)

    f10 = fact_table(10)
    perms, invs, lengths, dl, dr, ls, rs, shapes = build_sn_tables_nb(10, f10)
    sid, sdom = build_shape_dominance(shapes)
    offsets, buckets = build_descent_buckets(lengths, dl, dr, 9)
    kl_poly, kl_mu = make_kl_engine(perms, invs, lengths, dl, dr, f10)
    print(f"      Done in {time.time() - t0:.2f}s.")

    v = parse_perm("54321a9876", f10)
    w = parse_perm("89a4567123", f10)
    sv5 = left_mul(v, 4, perms, invs, f10)
    vs5 = right_mul(v, 4, perms, f10)

    # Verify §3 & Lemma 2 + Lemma 3 symmetries
    print("[2/5] Verifying Section 3, Lemma 2 (A_v=C_v, A_{s5 v}=C_{s5 v}), and symmetries...")
    assert int(lengths[v]) == 20 and int(lengths[w]) == 33
    assert bruhat_le_nb(perms[v], perms[w])
    assert int(perm_to_id_nb(invs[v], f10)) == v and int(perm_to_id_nb(invs[w], f10)) == w
    w0_conj = lambda p: np.array([9 - int(p[9 - i]) for i in range(10)], dtype=np.int8)
    assert np.array_equal(w0_conj(perms[v]), perms[v]) and np.array_equal(w0_conj(perms[w]), perms[w])
    assert int(dl[v]) == int(dr[v]) == ((1 << 9) - 1) ^ (1 << 4)
    assert int(dl[w]) == int(dr[w]) == ((1 << 2) | (1 << 6))

    def allowed(a: int, b: int) -> bool:
        if int(lengths[b]) - int(lengths[a]) < 2:
            return False
        if (int(dl[b]) & ~int(dl[a])) != 0 or (int(dr[b]) & ~int(dr[a])) != 0:
            return False
        if not sdom[sid[a], sid[b]]:
            return False
        return bool(bruhat_le_nb(perms[a], perms[b]))

    # Exhaustively verify zero allowed y < x for x in {v, sv5, vs5} (Lemma 2)
    for x in (v, sv5, vs5):
        dlx, drx, lx = int(dl[x]), int(dr[x]), int(lengths[x])
        comp_l = ((1 << 9) - 1) ^ dlx
        comp_r = ((1 << 9) - 1) ^ drx
        sub_l = comp_l
        while True:
            ml = (dlx | sub_l) << 9
            sub_r = comp_r
            while True:
                b = ml | (drx | sub_r)
                for pos in range(offsets[b], offsets[b + 1]):
                    y = int(buckets[pos])
                    if int(lengths[y]) > lx - 2:
                        break
                    assert not allowed(y, x), f"Unexpected allowed y < x: {pstr(perms[y])} < {pstr(perms[x])}"
                if sub_r == 0:
                    break
                sub_r = (sub_r - 1) & comp_r
            if sub_l == 0:
                break
            sub_l = (sub_l - 1) & comp_l

    # Verify zero z <= v has s_5 in D_L(z) or D_R(z) (Lemma 3, b_5 C_v = C_{s5 v})
    seen_v = {v}
    qv = deque([v])
    while qv:
        cur = qv.popleft()
        assert not ((int(dl[cur]) >> 4) & 1) and not ((int(dr[cur]) >> 4) & 1)
        pc = perms[cur]
        for i in range(9):
            if pc[i] > pc[i + 1]:
                dn = right_mul(cur, i, perms, f10)
                if dn not in seen_v:
                    seen_v.add(dn); qv.append(dn)
    assert len(seen_v) == 120 * 120

    # Verify Lemma 4 (explicit 4-step star path + orbit + Nil-Hecke intersection form I^0 = (2))
    print("[3/5] Verifying Lemma 4 (star transport & He-Williamson nil-Hecke intersection form I^0 = (2))...")
    # Check exact 4-step left-star path and descent memberships in PROOF.md Lemma 4
    cur_a, cur_b = sv5, w
    star_steps = [
        (2, 2, 3, "65321a9874", "89a3567124"),  # L*(s_3, s_4): s_3 in D_L, s_4 not in D_L
        (1, 1, 2, "65421a9873", "89a4567123"),  # L*(s_2, s_3): s_2 in D_L, s_3 not in D_L
        (5, 6, 5, "75421a9863", "79a4568123"),  # L*(s_6, s_7): s_7 in D_L, s_6 not in D_L
        (4, 5, 4, "65421a9873", "69a4578123"),  # L*(s_5, s_6): s_6 in D_L, s_5 not in D_L
    ]
    for st_idx, in_bit, out_bit, exp_a, exp_b in star_steps:
        for u_chk in (cur_a, cur_b):
            assert ((int(dl[u_chk]) >> in_bit) & 1) == 1 and ((int(dl[u_chk]) >> out_bit) & 1) == 0
        cur_a, cur_b = int(ls[cur_a, st_idx]), int(ls[cur_b, st_idx])
        assert cur_a != -1 and cur_b != -1 and allowed(cur_a, cur_b)
        assert pstr(perms[cur_a]) == exp_a and pstr(perms[cur_b]) == exp_b

    orb_L = {(sv5, w)}
    q_orb = deque([(sv5, w)])
    while q_orb:
        x, y = q_orb.popleft()
        assert allowed(x, y)
        for tbl in (ls, rs):
            for s_i in range(8):
                xs, ys = int(tbl[x, s_i]), int(tbl[y, s_i])
                if xs != -1 and ys != -1 and (xs, ys) not in orb_L:
                    orb_L.add((xs, ys))
                    q_orb.append((xs, ys))
    assert len(orb_L) == 19
    t_v = parse_perm("65421a9873", f10)
    t_w = parse_perm("69a4578123", f10)
    z0 = parse_perm("89a3567124", f10)
    assert (t_v, t_w) in orb_L and (v, z0) in orb_L

    id_tv_nh, id_tw_nh, seen10_nh = verify_nilhecke_lemma4(
        perms8, lengths8, dl8, dr8, ls8, rs8, sid8, sdom8, f8, perms, lengths, f10
    )

    # Verify KL polynomials in Section 5
    print("[4/5] Verifying exact Kazhdan-Lusztig polynomials P_{v, w}(q) and P_{v, s_7 s_1 w}(q)...")
    p_vw = kl_poly(v, w)
    assert p_vw == (1, 11, 48, 100, 91, 37, 5) and kl_mu(v, w) == 5

    w_L1 = left_mul(w, 0, perms, invs, f10)
    w_L2 = left_mul(w, 1, perms, invs, f10)
    # Check theta(w_L1)^-1 == w_L2
    w_L9 = int(perm_to_id_nb(w0_conj(perms[w_L1]), f10))
    assert int(perm_to_id_nb(invs[w_L9], f10)) == w_L2
    b_prime = left_mul(w_L1, 6, perms, invs, f10)
    p_vb = kl_poly(v, b_prime)
    assert p_vb == (1, 8, 25, 36, 24, 8, 1) and kl_mu(v, b_prime) == 1

    # Verify Bounds 1-4 in Section 5 via elementary zero rules (Z0)-(Z2)
    print("[5/5] Verifying all four generator bounds (L5 >= k+2, L4 >= 2k+4, L1 >= 2k+4, L2 >= 2k+3)...")
    orb_cache = {}
    zero_cache = {}

    def check_orb10(a: int, b: int):
        if (a, b) in orb_cache:
            return orb_cache[(a, b)]
        if not allowed(a, b):
            orb_cache[(a, b)] = None
            return None
        vis = {(a, b)}; qq = deque([(a, b)]); orb = [(a, b)]
        while qq:
            x, y = qq.popleft()
            for tbl in (ls, rs):
                for s_i in range(8):
                    xs, ys = int(tbl[x, s_i]), int(tbl[y, s_i])
                    if xs != -1 and ys != -1 and (xs, ys) not in vis:
                        if not allowed(xs, ys):
                            orb_cache[(a, b)] = None
                            return None
                        vis.add((xs, ys)); orb.append((xs, ys)); qq.append((xs, ys))
        res = (min(orb), orb)
        for p in orb:
            orb_cache[p] = res
        return res

    def elem_zero(a: int, b: int, depth: int = 2) -> bool:
        """True iff (a, b) is eliminated by elementary rules (Z0)-(Z2) of Section 5."""
        info = check_orb10(a, b)
        if info is None:
            return True
        if depth <= 0:
            return False
        canon, orb = info
        if (canon, depth) in zero_cache:
            return zero_cache[(canon, depth)]
        for vp, wp in orb:
            for sd, mk in ((0, dl), (1, dr)):
                for s_i in range(9):
                    if not ((int(mk[wp]) >> s_i) & 1):
                        continue
                    swp = left_mul(wp, s_i, perms, invs, f10) if sd == 0 else right_mul(wp, s_i, perms, f10)
                    if not bruhat_le_nb(perms[vp], perms[swp]):
                        svp = left_mul(vp, s_i, perms, invs, f10) if sd == 0 else right_mul(vp, s_i, perms, f10)
                        if elem_zero(svp, swp, depth - 1):
                            zero_cache[(canon, depth)] = True
                            return True
        zero_cache[(canon, depth)] = False
        return False

    def enum_z_candidates(a: int, top_b: int, lw_bound: int, s_gen: int):
        dla, dra, sa, la = int(dl[a]), int(dr[a]), int(sid[a]), int(lengths[a])
        out = []
        sub_l = dla
        while True:
            ml = sub_l << 9
            sub_r = dra
            while True:
                b = ml | sub_r
                for pos in range(offsets[b], offsets[b + 1]):
                    z = int(buckets[pos])
                    lz = int(lengths[z])
                    if lz >= lw_bound:
                        break
                    if lz < la + 2 or not ((int(dl[z]) >> s_gen) & 1):
                        continue
                    if sdom[sa, sid[z]] and bruhat_le_nb(perms[a], perms[z]) and bruhat_le_nb(perms[z], perms[top_b]):
                        out.append(z)
                if sub_r == 0:
                    break
                sub_r = (sub_r - 1) & dra
            if sub_l == 0:
                break
            sub_l = (sub_l - 1) & dla
        return out

    def bruhat_interval10(a: int, b: int):
        seen = {b}; qq = deque([b])
        la = int(lengths[a])
        while qq:
            u = qq.popleft(); pu = perms[u]
            if int(lengths[u]) <= la:
                continue
            for i in range(10):
                ui = int(pu[i]); best = -1
                for j in range(i + 1, 10):
                    uj = int(pu[j])
                    if uj < ui and uj > best:
                        tmp = pu.copy(); tmp[i], tmp[j] = uj, ui
                        zz = int(perm_to_id_nb(tmp, f10))
                        if zz not in seen and bruhat_le_nb(perms[a], perms[zz]):
                            seen.add(zz); qq.append(zz)
                        best = uj
        return seen

    def btilde_upper_bound_left(z: int, b: int, s_gen: int) -> int:
        """Rigorous upper bound on (B~_{L_{s_gen}})_{z, b} via Eq. (2b)."""
        sz = left_mul(z, s_gen, perms, invs, f10)
        assert elem_zero(z, b), f"(z, b) not zero: {pstr(perms[z])}, {pstr(perms[b])}"
        assert elem_zero(sz, b), f"(sz, b) not zero: {pstr(perms[sz])}, {pstr(perms[b])}"
        if not bruhat_le_nb(perms[z], perms[b]):
            return 0
        B_zb = kl_mu(z, b)
        iv = bruhat_interval10(z, b)
        for u in iv:
            if u in (z, b):
                continue
            if ((int(dl[u]) >> s_gen) & 1) == 0 and ((int(lengths[u]) - int(lengths[z])) & 1) == 1:
                if not elem_zero(u, b):
                    assert kl_mu(z, u) == 0, f"Nonzero mu*X term at u={pstr(perms[u])}"
        return B_zb

    lw = int(lengths[w])

    # Also verify directly in S_10 that every intermediate z in (t_v, t_w) is eliminated by (Z0)-(Z2):
    for z_nh in seen10_nh:
        if z_nh not in (id_tv_nh, id_tw_nh):
            assert elem_zero(id_tv_nh, z_nh, depth=2), f"S_10 elem_zero failed at {pstr(perms[z_nh])}"

    # Bound 1: L5 at (s_5 v, w) -> >= k + 2
    sw5 = left_mul(w, 4, perms, invs, f10)
    assert not allowed(sv5, sw5)
    surv_L5 = [z for z in enum_z_candidates(sv5, sw5, lw, 4) if not elem_zero(sv5, z)]
    assert {pstr(perms[z]) for z in surv_L5} == {"69a4578123", "69a3478125", "89a3467125"}
    for z in surv_L5:
        assert btilde_upper_bound_left(z, w, 4) == 0

    # Bound 2: L4 at (v, w) -> >= 5 + 2k - 0 - 1 = 2k + 4
    sw4 = left_mul(w, 3, perms, invs, f10)
    assert check_orb10(v, sw4) is None  # eliminated by (Z1)
    surv_L4 = [z for z in enum_z_candidates(v, sw4, lw, 3) if not elem_zero(v, z)]
    assert {pstr(perms[z]) for z in surv_L4} == {"59a3478126", "59a4678123", "89a3567124"}
    nl_ub_L4 = 0
    for z in surv_L4:
        ub = btilde_upper_bound_left(z, w, 3)
        if ub > 0:
            assert z == z0 and ub == 1
            nl_ub_L4 += 1 * ub  # X_{v, z0} = 1 (Lemma 4)
    assert 5 - nl_ub_L4 == 4

    # Bound 3: L1 at (v, w) -> X_{v, s_1 w} <= 1 via L7 at b_prime, and NL == 0 -> >= 2k + 4
    assert elem_zero(v, b_prime)
    sv7 = left_mul(v, 6, perms, invs, f10)
    assert not allowed(sv7, b_prime)
    iv_L7 = bruhat_interval10(v, b_prime)
    assert len(iv_L7) == 13106
    for u in iv_L7:
        if u in (v, b_prime):
            continue
        if ((int(dl[u]) >> 6) & 1) == 0 and ((int(lengths[u]) - int(lengths[v])) & 1) == 1:
            if not elem_zero(u, b_prime):
                assert kl_mu(v, u) == 0
    ub_v_wL1 = kl_mu(v, b_prime)
    assert ub_v_wL1 == 1

    surv_L1 = [z for z in enum_z_candidates(v, w_L1, lw, 0) if not elem_zero(v, z)]
    assert {pstr(perms[z]) for z in surv_L1} == {"89425a6713", "894a256713", "89a2456713"}
    for z in surv_L1:
        assert not bruhat_le_nb(perms[z], perms[w])
        assert btilde_upper_bound_left(z, w, 0) == 0
    assert 5 - ub_v_wL1 == 4

    # Bound 4: L2 at (v, w) -> X_{v, s_2 w} = X_{v, s_1 w} <= 1, NL <= 1 -> >= 2k + 3
    surv_L2 = [z for z in enum_z_candidates(v, w_L2, lw, 1) if not elem_zero(v, z)]
    assert {pstr(perms[z]) for z in surv_L2} == {
        "59a3468172", "59a3478126", "79a3458162", "89a3457126", "89a3567124", "89a3456172"
    }
    nl_ub_L2 = 0
    for z in surv_L2:
        ub = btilde_upper_bound_left(z, w, 1)
        if ub > 0:
            assert z == z0 and ub == 1
            nl_ub_L2 += 1 * ub
    assert 5 - ub_v_wL1 - nl_ub_L2 == 3

    print(f"\nALL CHECKS PASSED IN {time.time() - t0:.2f}s: Conjecture 6.2 (conj:kl-extremality) is DISPROVED in S_10.")


if __name__ == "__main__":
    main()

import sys
from math import gcd

# Primes up to 97: cheap trial division before anything heavier.
_SMALL = (
    2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61,
    67, 71, 73, 79, 83, 89, 97,
)
# Deterministic Miller-Rabin bases for n < 2**64.
_BASES = (2, 325, 9375, 28178, 450775, 9780504, 1795265022)


def is_prime(n):
    if n < 2:
        return False
    for p in _SMALL:
        if n % p == 0:
            return n == p
        if p * p > n:
            return True
    d = n - 1
    s = (d & -d).bit_length() - 1
    d >>= s
    for a in _BASES:
        a %= n
        if a == 0:
            continue
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(s - 1):
            x = (x * x) % n
            if x == n - 1:
                break
        else:
            return False
    return True


def pollard(n):
    """Brent's Pollard rho; returns a nontrivial factor of composite n."""
    if n % 2 == 0:
        return 2
    if n % 3 == 0:
        return 3
    # Deterministic pseudo-random stream (LCG) seeded from n: avoids the
    # cost of importing random and makes runs reproducible.  Successive
    # retries draw fresh (y, c) pairs from the same stream.
    state = (n ^ 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    m = 128  # gcd batch size
    while True:
        state = (state * 6364136223846793005 + 1442695040888963407) & 0xFFFFFFFFFFFFFFFF
        y = state % n
        state = (state * 6364136223846793005 + 1442695040888963407) & 0xFFFFFFFFFFFFFFFF
        c = state % (n - 1) + 1
        g = 1
        r = 1
        q = 1
        x = y
        ys = y
        while g == 1:
            x = y
            for _ in range(r):
                y = (y * y + c) % n
            k = 0
            while k < r and g == 1:
                ys = y
                lim = m if m < r - k else r - k
                # Accumulate the difference product in chunks of 8,
                # reducing mod n only between chunks: fewer big-int
                # divisions than reducing after every step, while the
                # unreduced product stays small (<= ~8*62 bits).
                done = 0
                while done < lim:
                    step = 8 if lim - done >= 8 else lim - done
                    for _ in range(step):
                        y = (y * y + c) % n
                        q *= x - y
                    q %= n
                    done += step
                g = gcd(q, n)
                k += m
            r <<= 1
        if g == n:
            # Batch overshot: replay the last block one step at a time.
            g = 1
            while g == 1:
                ys = (ys * ys + c) % n
                g = gcd(x - ys, n)
        if g != n:
            return g
        # Degenerate polynomial for this n; retry with fresh parameters.


def factor_into(n, out):
    # Iterative stack avoids recursion overhead / limits.
    stack = [n]
    while stack:
        v = stack.pop()
        if v == 1:
            continue
        if is_prime(v):
            out.append(v)
            continue
        d = pollard(v)
        stack.append(d)
        stack.append(v // d)


def _factor_remainder(n):
    out = []
    factor_into(n, out)
    return out


def _pm1_factors(remainders):
    """Pollard p-1 stage 1 (B=5000), batched 4 remainders per modulus.

    pow() runs in C, so one exponentiation modulo the product of four
    remainders tests all four at once: if p-1 is 5000-smooth for some
    prime factor p of a remainder, gcd(2**M - 1, remainder) reveals it.
    On hard semiprimes this finds roughly a fifth of the factors for a
    small fraction of the cost of running rho on all of them.  Returns a
    list parallel to `remainders` with a nontrivial factor or None.
    """
    bound = 5000
    sieve = bytearray(b"\x01") * (bound + 1)
    sieve[0:2] = b"\x00\x00"
    for i in range(2, int(bound ** 0.5) + 1):
        if sieve[i]:
            sieve[i * i::i] = b"\x00" * ((bound - i * i) // i + 1)
    exponent = 1
    for p in range(2, bound + 1):
        if sieve[p]:
            q = p
            while q * p <= bound:
                q *= p
            exponent *= q
    results = [None] * len(remainders)
    for start in range(0, len(remainders), 4):
        chunk = remainders[start:start + 4]
        modulus = 1
        for v in chunk:
            modulus *= v
        r = pow(2, exponent, modulus) - 1
        for i, v in enumerate(chunk):
            g = gcd(r % v, v)
            if 1 < g < v:
                results[start + i] = g
    return results


def _prepare(n):
    """Strip small factors; return (small_factors, remainder)."""
    out = []
    for p in _SMALL:
        if p * p > n:
            break
        while n % p == 0:
            out.append(p)
            n //= p
    return out, n


def solve_values(values):
    # Deduplicate while remembering positions.
    unique = list(dict.fromkeys(values))
    factors = {}       # value -> list of prime factors (being built)
    pending = []       # (value, remainder) still needing hard factoring
    for v in unique:
        if v < 2:
            factors[v] = []
            continue
        small, rem = _prepare(v)
        factors[v] = small
        if rem == 1:
            pass
        elif is_prime(rem):
            small.append(rem)
        else:
            pending.append([v, rem])

    if pending:
        # p-1 pre-pass only when there are enough large hard remainders
        # for the batched exponentiation to pay for itself; small or few
        # remainders go straight to rho.
        big = [item for item in pending if item[1] > 10 ** 12]
        if len(big) >= 8:
            found = _pm1_factors([rem for _, rem in big])
            still = []
            for item, d in zip(big, found):
                if d is None:
                    still.append(item)
                else:
                    v, rem = item
                    factors[v].extend(_factor_remainder(d))
                    factors[v].extend(_factor_remainder(rem // d))
            big_ids = {id(item) for item in big}
            pending = [item for item in pending if id(item) not in big_ids]
            pending.extend(still)

    if pending:
        remainders = [rem for _, rem in pending]
        factored = None
        # With this many hard remainders left, serial rho risks the time
        # limit; spread them over cores when available.  Any failure
        # (restricted sandbox, no semaphores, ...) falls back to serial.
        if len(remainders) >= 40:
            try:
                import os
                import multiprocessing as mp

                procs = min(os.cpu_count() or 1, 8, len(remainders))
                if procs > 1:
                    with mp.get_context("fork").Pool(procs) as pool:
                        factored = pool.map(
                            _factor_remainder, remainders, chunksize=1
                        )
            except Exception:
                factored = None
        if factored is None:
            factored = [_factor_remainder(rem) for rem in remainders]
        for (v, _), facs in zip(pending, factored):
            factors[v].extend(facs)

    lines = []
    for v in values:
        facs = factors[v]
        facs.sort()
        lines.append(" ".join(map(str, facs)))
    return lines


def solve_text(data):
    nums = data.split()
    if not nums:
        return None
    count = int(nums[0])
    values = [int(tok) for tok in nums[1:1 + count]]
    lines = solve_values(values)
    return "\n".join(lines) + ("\n" if lines else "")


def main():
    data = sys.stdin.buffer.read()
    result = solve_text(data)
    if result is not None:
        sys.stdout.write(result)
        return
    # Fallback only when stdin is empty: /input/<id>.in -> /output/<id>.out
    import glob
    import os

    for path in sorted(glob.glob("/input/*.in")):
        with open(path, "rb") as fh:
            result = solve_text(fh.read())
        if result is None:
            continue
        os.makedirs("/output", exist_ok=True)
        out_path = "/output/" + os.path.splitext(os.path.basename(path))[0] + ".out"
        with open(out_path, "w") as fh:
            fh.write(result)


if __name__ == "__main__":
    main()

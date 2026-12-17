"""Steiner systems S(2, m, V): checks, constructions and defaults.

A Steiner system S(2, m, V) is a set of m-element blocks of the points
0, ..., V - 1 such that every pair of points lies in exactly one block.
Every public constructor returns a canonical array of shape
``(n_blocks, block_size)`` with sorted rows in lexicographic order.
"""

from functools import lru_cache
from itertools import combinations, product

import numpy as np

__all__ = [
    "SMALL_STEINER_SYSTEMS",
    "affine_geometry",
    "check_steiner_system",
    "cyclic_steiner_system",
    "design_summary",
    "projective_geometry",
    "steiner_system",
    "steiner_triple_system",
]

# Every pair with 3 <= block_size < n_points < 20 for which a system exists.
# The order must match the rows of the small systems of `tab:steiner-small`.
SMALL_STEINER_SYSTEMS = ((7, 3), (9, 3), (13, 3), (13, 4), (15, 3), (16, 4), (19, 3))


def check_steiner_system(blocks, n_points=None):
    """Validate a Steiner system S(2, m, V) and return it in canonical form.

    Parameters
    ----------
    blocks : array-like of shape (n_blocks, block_size)
        Integer blocks. Every block has the same size.
    n_points : int, default=None
        Number of points V. The default is the largest label plus one.

    Returns
    -------
    blocks : ndarray of shape (n_blocks, block_size), dtype intp
        Each row is sorted. The rows are in lexicographic order.

    Raises
    ------
    ValueError
        If the blocks are ragged, a label is out of range, a block repeats
        a label, or some pair of points is not in exactly one block.

    Examples
    --------
    >>> check_steiner_system([(2, 0, 1)])
    array([[0, 1, 2]])
    """
    try:
        arr = np.asarray(blocks)
    except ValueError:
        raise ValueError("All blocks must have the same size.") from None
    if arr.ndim != 2:
        raise ValueError(
            f"blocks must be a 2-D array of equal-sized blocks, got {arr.ndim} dimensions."
        )
    if arr.dtype.kind not in "iu":
        raise ValueError("Block labels must be integers.")
    n_blocks, block_size = arr.shape
    if block_size < 2:
        raise ValueError(f"Blocks must hold at least 2 points, got {block_size}.")
    arr = np.sort(arr.astype(np.intp), axis=1)
    if n_points is None:
        n_points = int(arr.max()) + 1
    if arr.min() < 0 or arr.max() >= n_points:
        raise ValueError(f"Labels must lie in 0..{n_points - 1}.")
    if np.any(arr[:, 1:] == arr[:, :-1]):
        raise ValueError("A block repeats a label.")
    arr = np.ascontiguousarray(arr[np.lexsort(arr.T[::-1])])

    incidence = np.zeros((n_blocks, n_points), dtype=np.intp)
    incidence[np.arange(n_blocks)[:, None], arr] = 1
    pair_counts = incidence.T @ incidence
    bad = pair_counts != 1
    np.fill_diagonal(bad, False)
    if bad.any():
        i, j = np.argwhere(np.triu(bad))[0]
        raise ValueError(
            f"The pair ({i}, {j}) is in {pair_counts[i, j]} blocks. "
            "Every pair must be in exactly one block."
        )
    return arr


def _prime_power(q):
    """Return (p, k) with q == p**k and p prime, or raise ValueError."""
    if not isinstance(q, (int, np.integer)) or q < 2:
        raise ValueError(f"{q!r} is not a prime power.")
    p = next(f for f in range(2, q + 1) if q % f == 0)
    k, rest = 0, int(q)
    while rest % p == 0:
        rest //= p
        k += 1
    if rest != 1:
        raise ValueError(f"{q} is not a prime power.")
    return p, k


def _poly_mul_table(p, k, low):
    """Multiplication table of GF(p)[x] modulo x**k + sum(low[i] * x**i)."""
    q = p**k
    digits = np.array([[(a // p**i) % p for i in range(k)] for a in range(q)])
    table = np.zeros((q, q), dtype=np.intp)
    for a, b in product(range(q), repeat=2):
        prod = np.convolve(digits[a], digits[b]) % p if k > 1 else digits[a] * digits[b]
        prod = list(prod) + [0] * (2 * k - 1 - len(prod))
        for d in range(2 * k - 2, k - 1, -1):
            c, prod[d] = prod[d], 0
            for i in range(k):
                prod[d - k + i] = (prod[d - k + i] - c * low[i]) % p
        table[a, b] = sum(int(prod[i] % p) * p**i for i in range(k))
    return table


@lru_cache(maxsize=None)
def _finite_field(order):
    """Return the addition and multiplication tables of GF(order).

    Elements are labelled 0..order-1, with 0 the additive identity and 1 the
    multiplicative identity. An element is an integer whose base-p digits are
    polynomial coefficients, least significant digit first.
    """
    p, k = _prime_power(order)
    digits = np.array([[(a // p**i) % p for i in range(k)] for a in range(order)])
    weights = p ** np.arange(k)
    add = ((digits[:, None, :] + digits[None, :, :]) % p) @ weights
    # Try the monic polynomials of degree k in order. The first one without
    # zero divisors is irreducible.
    for c in range(order):
        low = [(c // p**i) % p for i in range(k)]
        mul = _poly_mul_table(p, k, low)
        if not np.any(mul[1:, 1:] == 0):
            break
    add.flags.writeable = False
    mul.flags.writeable = False
    return add, mul


def cyclic_steiner_system(n_points, base_blocks):
    """Build a Steiner system by developing base blocks modulo ``n_points``.

    Parameters
    ----------
    n_points : int
        Number of points V.
    base_blocks : sequence of sequences of int
        Blocks whose translates ``{(x + t) % n_points}`` form the system.
        Repeated translates (a short orbit) are kept once.

    Returns
    -------
    blocks : ndarray of shape (n_blocks, block_size)

    Raises
    ------
    ValueError
        If the translates do not form a Steiner system.

    Examples
    --------
    >>> cyclic_steiner_system(7, [(0, 1, 3)]).shape
    (7, 3)
    """
    translates = {
        tuple(sorted((x + t) % n_points for x in block))
        for block in base_blocks
        for t in range(n_points)
    }
    return check_steiner_system(sorted(translates), n_points)


def projective_geometry(dim, order):
    """Points and lines of the projective geometry PG(dim, order).

    The system is S(2, q + 1, (q**(dim + 1) - 1) / (q - 1)) with q = ``order``.
    A point is a nonzero vector of GF(q)**(dim + 1) whose first nonzero
    coordinate is 1. Its label is its rank in the lexicographic order of the
    coordinate tuples.

    Parameters
    ----------
    dim : int
        Projective dimension, at least 2. The value 2 gives the projective plane.
    order : int
        Prime power q.

    Returns
    -------
    blocks : ndarray of shape (n_lines, order + 1)

    Examples
    --------
    >>> projective_geometry(2, 2).shape
    (7, 3)
    """
    if dim < 2:
        raise ValueError(f"dim must be at least 2, got {dim}.")
    q = order
    add, mul = _finite_field(q)
    inv = {int(a): int(b) for a, b in np.argwhere(mul == 1)}
    index = {}
    for v in product(range(q), repeat=dim + 1):
        lead = next((c for c in v if c), 0)
        if lead == 1:
            index[v] = len(index)
    points = list(index)

    def normalize(v):
        s = inv[next(c for c in v if c)]
        return tuple(int(mul[s, c]) for c in v)

    lines = set()
    for x, y in combinations(points, 2):
        line = {index[y]}
        for t in range(q):
            line.add(index[normalize([int(add[a, mul[t, b]]) for a, b in zip(x, y)])])
        lines.add(tuple(sorted(line)))
    return check_steiner_system(sorted(lines), len(points))


def affine_geometry(dim, order):
    """Points and lines of the affine geometry AG(dim, order).

    The system is S(2, q, q**dim) with q = ``order``. The point
    ``(x_0, ..., x_{dim-1})`` has label ``sum(x_i * q**(dim - 1 - i))``.

    Parameters
    ----------
    dim : int
        Dimension, at least 2. The value 2 gives the affine plane.
    order : int
        Prime power q.

    Returns
    -------
    blocks : ndarray of shape (n_lines, order)

    Examples
    --------
    >>> affine_geometry(2, 3).shape
    (12, 3)
    """
    if dim < 2:
        raise ValueError(f"dim must be at least 2, got {dim}.")
    q = order
    add, mul = _finite_field(q)
    points = np.array(list(product(range(q), repeat=dim)))
    weights = q ** np.arange(dim - 1, -1, -1)
    lines = []
    for direction in points[1:]:
        cols = [(add[points, mul[t, direction]] @ weights) for t in range(q)]
        lines.append(np.stack(cols, axis=1))
    lines = np.unique(np.sort(np.concatenate(lines), axis=1), axis=0)
    return check_steiner_system(lines, q**dim)


def steiner_triple_system(n_points):
    """Build a Steiner triple system S(2, 3, n_points).

    Uses the Bose construction for ``n_points = 3 mod 6`` and the Skolem
    construction for ``n_points = 1 mod 6``.

    Parameters
    ----------
    n_points : int
        Number of points, at least 3, equal to 1 or 3 modulo 6.

    Returns
    -------
    blocks : ndarray of shape (n_points * (n_points - 1) / 6, 3)

    Examples
    --------
    >>> steiner_triple_system(7).shape
    (7, 3)
    """
    if n_points < 3 or n_points % 6 not in (1, 3):
        raise ValueError(
            f"Steiner triple systems exist only for n_points = 1 or 3 mod 6, got {n_points}."
        )
    blocks = []
    if n_points % 6 == 3:
        t = (n_points - 3) // 6
        n = 2 * t + 1

        def point(x, i):
            return (i % 3) * n + x

        for x in range(n):
            blocks.append([point(x, 0), point(x, 1), point(x, 2)])
        for x, y in combinations(range(n), 2):
            z = ((x + y) * (t + 1)) % n
            for i in range(3):
                blocks.append([point(x, i), point(y, i), point(z, i + 1)])
    else:
        t = (n_points - 1) // 6
        n = 2 * t

        def point(x, i):
            return (i % 3) * n + x

        def op(x, y):
            k, r = divmod((x + y) % n, 2)
            return k if r == 0 else t + k

        infinity = 3 * n
        for x in range(t):
            blocks.append([point(x, 0), point(x, 1), point(x, 2)])
            for i in range(3):
                blocks.append([infinity, point(t + x, i), point(x, i + 1)])
        for x, y in combinations(range(n), 2):
            for i in range(3):
                blocks.append([point(x, i), point(y, i), point(op(x, y), i + 1)])
    return check_steiner_system(blocks, n_points)


_DEFAULTS = {
    (7, 3): lambda: projective_geometry(2, 2),
    (9, 3): lambda: affine_geometry(2, 3),
    (13, 3): lambda: cyclic_steiner_system(13, [(0, 1, 4), (0, 2, 7)]),
    (13, 4): lambda: projective_geometry(2, 3),
    (15, 3): lambda: projective_geometry(3, 2),
    (16, 4): lambda: affine_geometry(2, 4),
    (19, 3): lambda: cyclic_steiner_system(19, [(0, 1, 8), (0, 2, 5), (0, 4, 13)]),
}
assert tuple(_DEFAULTS) == SMALL_STEINER_SYSTEMS


def _check_admissible(n_points, block_size):
    """Raise ValueError if a necessary condition for S(2, m, V) fails."""
    v, m = n_points, block_size
    if (v - 1) % (m - 1) != 0:
        why = (
            "(n_points - 1) must be divisible by (block_size - 1), "
            f"but {v - 1} is not divisible by {m - 1}"
        )
    elif v * (v - 1) % (m * (m - 1)) != 0:
        why = (
            "block_size * (block_size - 1) must divide n_points * (n_points - 1), "
            f"but {m * (m - 1)} does not divide {v * (v - 1)}"
        )
    elif v < m * m - m + 1:
        why = f"Fisher's inequality needs n_points >= {m * m - m + 1}"
    else:
        return
    raise ValueError(f"No Steiner system S(2, {m}, {v}) exists. {why}.")


def _exact_power(n, base):
    """Return d >= 2 with base**d == n, or None."""
    d = 2
    while base**d < n:
        d += 1
    return d if base**d == n else None


def _is_prime_power(q):
    try:
        _prime_power(q)
    except ValueError:
        return False
    return True


def steiner_system(n_points, block_size=2):
    """Return a Steiner system S(2, block_size, n_points).

    The system for a small pair of sizes comes from a table of defaults
    (see ``SMALL_STEINER_SYSTEMS``). Systems of one size can differ. For 15
    and 19 points the default is one whose automorphism group takes any pair
    of points to any other pair, so all pairs of outer folds play the same
    role. For 13 points and block size 3 no such system exists, and the
    default is the cyclic one. Other sizes use an affine or a projective
    geometry when one fits, and the Bose or Skolem triple system for the
    remaining sizes with block size 3. The systems with 7 or 9 points and
    block size 3, and with 13 or 16 points and block size 4, are unique up
    to relabelling of the points.

    Parameters
    ----------
    n_points : int
        Number of points V, the number of outer folds.
    block_size : int, default=2
        Block size m, with 2 <= m < V.

    Returns
    -------
    blocks : ndarray of shape (n_blocks, block_size)
        Canonical array: sorted rows in lexicographic order.

    Raises
    ------
    ValueError
        If no such system exists, or if none is built in.

    Examples
    --------
    >>> steiner_system(7, 3)
    array([[0, 1, 2],
           [0, 3, 4],
           [0, 5, 6],
           [1, 3, 5],
           [1, 4, 6],
           [2, 3, 6],
           [2, 4, 5]])
    """
    for name, value in (("n_points", n_points), ("block_size", block_size)):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
            raise ValueError(f"{name} must be an integer, got {value!r}.")
    n_points, block_size = int(n_points), int(block_size)
    if not 2 <= block_size < n_points:
        raise ValueError(
            "Need 2 <= block_size < n_points, "
            f"got block_size={block_size} and n_points={n_points}."
        )
    _check_admissible(n_points, block_size)

    if block_size == 2:
        return check_steiner_system(list(combinations(range(n_points), 2)), n_points)
    if (n_points, block_size) in _DEFAULTS:
        return _DEFAULTS[(n_points, block_size)]()
    if _is_prime_power(block_size):
        d = _exact_power(n_points, block_size)
        if d is not None:
            return affine_geometry(d, block_size)
    q = block_size - 1
    if _is_prime_power(q):
        d = 2
        while (q ** (d + 1) - 1) // (q - 1) < n_points:
            d += 1
        if (q ** (d + 1) - 1) // (q - 1) == n_points:
            return projective_geometry(d, q)
    if block_size == 3:
        return steiner_triple_system(n_points)
    raise ValueError(
        f"No construction of S(2, {block_size}, {n_points}) is built in. "
        "Pass your own blocks to SteinerSplit(blocks=...)."
    )


def design_summary(n_folds, block_size):
    """Cost of a Steiner design when it is used for nested cross-validation.

    The design is not built.

    Parameters
    ----------
    n_folds : int
        Number of outer folds V.
    block_size : int
        Block size m, with 2 <= m < V.

    Returns
    -------
    summary : dict
        Keys: ``n_folds``, ``block_size``, ``n_inner_folds`` (folds in each
        inner split), ``n_inner_fits`` (inner fits per candidate setting, one
        per block), ``n_inner_fits_standard`` (inner fits per candidate in
        standard nested CV with the same fold counts) and
        ``inner_train_fraction``.

    Examples
    --------
    >>> design_summary(7, 3)["n_inner_fits"]
    7
    """
    if not 2 <= block_size < n_folds:
        raise ValueError(
            f"Need 2 <= block_size < n_folds, got block_size={block_size} and n_folds={n_folds}."
        )
    _check_admissible(n_folds, block_size)
    v, m = n_folds, block_size
    n_inner_folds = (v - 1) // (m - 1)
    return {
        "n_folds": v,
        "block_size": m,
        "n_inner_folds": n_inner_folds,
        "n_inner_fits": v * n_inner_folds // m,
        "n_inner_fits_standard": v * n_inner_folds,
        "inner_train_fraction": (v - m) / v,
    }

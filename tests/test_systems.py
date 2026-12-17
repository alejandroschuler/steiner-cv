"""Tests for the Steiner system constructions and checks."""

from collections import deque
from itertools import combinations

import numpy as np
import pytest

from steinercv._systems import (
    SMALL_STEINER_SYSTEMS,
    _check_admissible,
    _finite_field,
    affine_geometry,
    check_steiner_system,
    cyclic_steiner_system,
    design_summary,
    projective_geometry,
    steiner_system,
    steiner_triple_system,
)


def brute_force_ok(blocks, n_points):
    """Count the blocks that hold each pair, without the module's checker."""
    counts = {pair: 0 for pair in combinations(range(n_points), 2)}
    for block in blocks:
        assert len(set(block)) == len(block)
        assert all(0 <= x < n_points for x in block)
        for pair in combinations(sorted(int(x) for x in block), 2):
            counts[pair] += 1
    return all(c == 1 for c in counts.values())


def assert_canonical(blocks, n_points, block_size):
    n_blocks = n_points * (n_points - 1) // (block_size * (block_size - 1))
    assert isinstance(blocks, np.ndarray)
    assert blocks.shape == (n_blocks, block_size)
    assert blocks.dtype == np.intp
    assert np.all(np.diff(blocks, axis=1) > 0)
    rows = [tuple(r) for r in blocks.tolist()]
    assert rows == sorted(rows)
    assert brute_force_ok(blocks, n_points)


@pytest.mark.parametrize("v, m", SMALL_STEINER_SYSTEMS)
def test_small_systems_are_canonical_and_valid(v, m):
    assert_canonical(steiner_system(v, m), v, m)


SUMMARY_ROWS = [
    (7, 3, 3, 7, 21, 0.57),
    (9, 3, 4, 12, 36, 0.67),
    (13, 3, 6, 26, 78, 0.77),
    (13, 4, 4, 13, 52, 0.69),
    (15, 3, 7, 35, 105, 0.80),
    (16, 4, 5, 20, 80, 0.75),
    (19, 3, 9, 57, 171, 0.84),
]


@pytest.mark.parametrize("v, m, inner, fits, standard, frac", SUMMARY_ROWS)
def test_design_summary_rows(v, m, inner, fits, standard, frac):
    s = design_summary(v, m)
    assert (s["n_folds"], s["block_size"]) == (v, m)
    assert s["n_inner_folds"] == inner
    assert s["n_inner_fits"] == fits
    assert s["n_inner_fits_standard"] == standard
    assert round(s["inner_train_fraction"], 2) == frac
    assert len(steiner_system(v, m)) == s["n_inner_fits"]


def test_design_summary_rejects_bad_input():
    with pytest.raises(ValueError, match="exists"):
        design_summary(8, 3)
    with pytest.raises(ValueError):
        design_summary(5, 5)


def admissible(v, m):
    try:
        _check_admissible(v, m)
    except ValueError:
        return False
    return True


def test_table_is_complete():
    found = sorted((v, m) for v in range(4, 20) for m in range(3, v) if admissible(v, m))
    assert found == sorted(SMALL_STEINER_SYSTEMS)
    assert list(SMALL_STEINER_SYSTEMS) == sorted(SMALL_STEINER_SYSTEMS)


@pytest.mark.parametrize("v", [3, 4, 5, 8, 12])
def test_block_size_two_gives_all_pairs(v):
    blocks = steiner_system(v, 2)
    assert blocks.tolist() == [list(p) for p in combinations(range(v), 2)]


def test_default_block_size_is_two():
    assert steiner_system(5).shape == (10, 2)


def test_triple_systems():
    for v in range(3, 100):
        if v % 6 in (1, 3):
            assert_canonical(steiner_triple_system(v), v, 3)
        else:
            with pytest.raises(ValueError, match="1 or 3 mod 6"):
                steiner_triple_system(v)


@pytest.mark.parametrize("q", [2, 3, 4, 5, 7, 8, 9])
def test_planes(q):
    n = q * q + q + 1
    assert_canonical(projective_geometry(2, q), n, q + 1)
    assert_canonical(affine_geometry(2, q), q * q, q)


@pytest.mark.parametrize(
    "build, dim, q, n, m",
    [
        (projective_geometry, 3, 2, 15, 3),
        (projective_geometry, 3, 3, 40, 4),
        (affine_geometry, 3, 3, 27, 3),
    ],
)
def test_higher_geometries(build, dim, q, n, m):
    assert_canonical(build(dim, q), n, m)


def test_fano_labelling():
    # Lines of PG(2,2) are the triples k1 ^ k2 ^ k3 == 0 of labels shifted by one.
    blocks = projective_geometry(2, 2)
    expected = {
        tuple(sorted((a - 1, b - 1, (a ^ b) - 1)))
        for a, b in combinations(range(1, 8), 2)
    }
    assert {tuple(r) for r in blocks.tolist()} == expected


@pytest.mark.parametrize("build", [projective_geometry, affine_geometry])
@pytest.mark.parametrize("q", [6, 10])
def test_geometries_reject_non_prime_power(build, q):
    with pytest.raises(ValueError, match="prime power"):
        build(2, q)


@pytest.mark.parametrize("order", [4, 8, 9, 16, 25, 27])
def test_finite_field(order):
    add, mul = _finite_field(order)
    elements = np.arange(order)
    for table, rows in ((add, elements), (mul[1:, 1:], elements[1:])):
        for row in table:
            assert sorted(row) == rows.tolist()
        for col in table.T:
            assert sorted(col) == rows.tolist()
    assert np.all(add[0] == elements) and np.all(add[:, 0] == elements)
    assert np.all(mul[1] == elements) and np.all(mul[:, 1] == elements)
    assert np.all(mul[0] == 0)
    a, b, c = np.meshgrid(elements, elements, elements, indexing="ij")
    assert np.array_equal(mul[a, add[b, c]], add[mul[a, b], mul[a, c]])
    assert np.array_equal(mul, mul.T) and np.array_equal(add, add.T)


def test_finite_field_rejects_non_prime_power():
    with pytest.raises(ValueError, match="prime power"):
        _finite_field(12)


@pytest.mark.parametrize(
    "v, m",
    [(21, 3), (25, 3), (21, 5), (25, 5), (31, 6), (27, 3), (40, 4), (64, 4)],
)
def test_dispatch_beyond_table(v, m):
    assert_canonical(steiner_system(v, m), v, m)


def test_triple_systems_prefer_geometries():
    assert np.array_equal(steiner_system(27, 3), affine_geometry(3, 3))
    assert np.array_equal(steiner_system(31, 3), projective_geometry(4, 2))
    assert np.array_equal(steiner_system(21, 3), steiner_triple_system(21))


def test_no_construction_built_in():
    with pytest.raises(ValueError, match="No construction of S\\(2, 4, 25\\) is built in") as e:
        steiner_system(25, 4)
    assert "exists" not in str(e.value)
    assert "SteinerSplit(blocks=...)" in str(e.value)


@pytest.mark.parametrize("v, m", [(8, 3), (10, 4), (16, 6)])
def test_non_admissible(v, m):
    with pytest.raises(ValueError, match="exists"):
        steiner_system(v, m)


@pytest.mark.parametrize("v, m", [(5, 5), (5, 6), (7, 1), (7, 0), (7, -2)])
def test_bad_sizes(v, m):
    with pytest.raises(ValueError):
        steiner_system(v, m)


def fano_blocks():
    return projective_geometry(2, 2).tolist()


def test_check_accepts_any_order_and_tuples():
    shuffled = [tuple(reversed(b)) for b in reversed(fano_blocks())]
    out = check_steiner_system(shuffled)
    assert np.array_equal(out, projective_geometry(2, 2))
    assert out.dtype == np.intp


def test_check_accepts_one_block():
    assert check_steiner_system([[0, 1, 2]]).tolist() == [[0, 1, 2]]


def test_check_rejections():
    fano = fano_blocks()
    with pytest.raises(ValueError, match="same size"):
        check_steiner_system([[0, 1, 2], [0, 3]])
    with pytest.raises(ValueError, match="repeats"):
        check_steiner_system([[0, 1, 1]])
    with pytest.raises(ValueError, match="Labels must lie"):
        check_steiner_system(fano, n_points=6)
    with pytest.raises(ValueError, match="Labels must lie"):
        check_steiner_system([[-1, 0, 1]])
    with pytest.raises(ValueError, match="in 2 blocks"):
        check_steiner_system(fano + [[0, 1, 2]])
    with pytest.raises(ValueError, match="in 0 blocks"):
        check_steiner_system(fano[1:])
    with pytest.raises(ValueError, match="at least 2"):
        check_steiner_system([[0], [1]])
    with pytest.raises(ValueError):
        check_steiner_system([0, 1, 2])


def test_cyclic_rejects_wrong_base_blocks():
    with pytest.raises(ValueError):
        cyclic_steiner_system(13, [(0, 1, 4), (0, 2, 6)])


def test_cyclic_short_orbit():
    # The block (0, 5, 10) mod 15 has 5 translates, which are kept once.
    out = cyclic_steiner_system(15, [(0, 1, 4), (0, 2, 8), (0, 5, 10)])
    assert_canonical(out, 15, 3)


def orbit_size(blocks, perms):
    """Check that each permutation fixes the system, then grow the pair orbit of {0, 1}."""
    block_set = {tuple(b) for b in blocks.tolist()}
    for perm in perms:
        assert sorted(perm) == list(range(len(perm)))
        assert {tuple(sorted(perm[x] for x in b)) for b in block_set} == block_set
    seen = {(0, 1)}
    queue = deque(seen)
    while queue:
        a, b = queue.popleft()
        for perm in perms:
            pair = tuple(sorted((perm[a], perm[b])))
            if pair not in seen:
                seen.add(pair)
                queue.append(pair)
    return len(seen)


def test_pair_symmetry_of_netto_system():
    perms = [[(x + 1) % 19 for x in range(19)], [(4 * x) % 19 for x in range(19)]]
    assert orbit_size(steiner_system(19, 3), perms) == 19 * 18 // 2


def test_pair_symmetry_of_pg32():
    perms = []
    for i in range(4):
        for j in range(4):
            if i != j:
                perms.append(
                    [(k ^ (((k >> j) & 1) << i)) - 1 for k in range(1, 16)]
                )
    assert len(perms) == 12
    assert orbit_size(steiner_system(15, 3), perms) == 15 * 14 // 2

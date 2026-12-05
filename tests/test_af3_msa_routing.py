"""Row selection parity and gather scope on synthetic alignments."""
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from hallucination_lab.backends._af3.features import (
    create_msa_feat_with_soft_query,
    sample_msa_rows,
)


class SyntheticMSA(NamedTuple):
    rows: jax.Array
    mask: jax.Array
    deletion_matrix: jax.Array
    profile: jax.Array
    deletion_mean: jax.Array
    num_alignments: jax.Array

    def index_msa_rows(self, indices):
        return self._replace(rows=self.rows[indices], mask=self.mask[indices],
                             deletion_matrix=self.deletion_matrix[indices])


def alignment():
    rows = jnp.arange(24).reshape(8, 3)
    mask = jnp.array([[1, 1, 0], [0, 0, 0], [1, 0, 1], [0, 0, 0],
                      [0, 1, 1], [1, 0, 0], [0, 0, 0], [0, 0, 0]], bool)
    deletions = (rows % 5).astype(jnp.float32)
    return SyntheticMSA(rows, mask, deletions, jax.nn.one_hot(rows, 31).mean(0),
                        deletions.mean(0), mask.any(1).sum())


def random_order(key, logits):
    return jnp.argsort(logits + jax.random.gumbel(key, logits.shape))[::-1]


@pytest.mark.parametrize("take", [0, 1, 3, 7, 8, 11])
def test_shuffle_then_truncate_composes_into_one_gather(take):
    msa = alignment()
    for seed in (13, 32):
        key = jax.random.PRNGKey(seed)
        expected_key, sample_key = jax.random.split(key)
        order = random_order(sample_key, jnp.where(msa.mask.any(1), 0.0, -1e6))
        expected = msa.index_msa_rows(order).index_msa_rows(jnp.arange(take))
        gathered_shapes = []

        class RecordingMSA:
            mask = msa.mask

            def index_msa_rows(self, indices):
                gathered_shapes.append(indices.shape)
                return msa.index_msa_rows(indices)

        actual, source, next_key = sample_msa_rows(key, RecordingMSA(), take, random_order)
        assert gathered_shapes == [(take,)]
        np.testing.assert_array_equal(next_key, expected_key)
        np.testing.assert_array_equal(source, order[jnp.arange(take)])
        for field in msa._fields:
            np.testing.assert_array_equal(getattr(actual, field), getattr(expected, field))


@pytest.mark.parametrize("query_only", [False, True])
@pytest.mark.parametrize("take", [2, 3, 8])
def test_soft_query_and_gradients_follow_original_rows(query_only, take):
    msa = alignment()
    if query_only:
        msa = msa._replace(rows=jnp.where(msa.mask, msa.rows[0], msa.rows))
    order = jnp.array([5, 2, 0, 4, 7, 6, 3, 1])
    selected, source, _ = sample_msa_rows(jax.random.PRNGKey(1), msa, take,
                                          lambda key, logits: order)
    pseudo = jnp.full((3, 31), 1 / 31)
    design = jnp.array([True, False, True])
    def expected(p):
        return create_msa_feat_with_soft_query(msa, p, design, query_only=query_only)[order[:take]]

    def actual(p):
        return create_msa_feat_with_soft_query(selected, p, design, query_only=query_only,
                                               source_rows=source)

    np.testing.assert_array_equal(actual(pseudo), expected(pseudo))
    weights = jnp.arange(take * 3 * 34, dtype=jnp.float32).reshape(take, 3, 34)

    def gradient(f):
        return jax.grad(lambda p: (f(p) * weights).sum())(pseudo)

    np.testing.assert_array_equal(gradient(actual), gradient(expected))


def test_runtime_shuffle_and_truncate_on_synthetic_msa():
    """Use the installed AF3 runtime as an independent oracle when available."""
    native = pytest.importorskip("alphafold3.model.network.featurization")
    features = pytest.importorskip("alphafold3.model.features")
    batch = alignment()
    for mask in (batch.mask, jnp.zeros_like(batch.mask)):
        msa = features.MSA(**batch._replace(mask=mask, num_alignments=mask.any(1).sum())._asdict())
        for seed in (4, 15):
            key = jax.random.PRNGKey(seed)
            shuffled, expected_key = native.shuffle_msa(key, msa)
            for take in (1, 3, 6, 8, 10):
                expected = native.truncate_msa_batch(shuffled, take)
                selected, source, next_key = sample_msa_rows(
                    key, msa, take, native.gumbel_argsort_sample_idx)
                np.testing.assert_array_equal(next_key, expected_key)
                np.testing.assert_array_equal(msa.rows[source], expected.rows)
                for field in batch._fields:
                    np.testing.assert_array_equal(getattr(selected, field), getattr(expected, field))
                np.testing.assert_array_equal(native.create_msa_feat(selected),
                                              native.create_msa_feat(expected))

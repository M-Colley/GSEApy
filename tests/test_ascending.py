"""ascending=True must rank in ascending order, which negates every ES here."""

import numpy as np
import pandas as pd
import pytest

import gseapy as gp

GENES = [f"G{i}" for i in range(200)]
GENE_SETS = {"s1": GENES[:20], "s2": GENES[50:90]}
KW = dict(outdir=None, min_size=5, no_plot=True, threads=1)


def _es(res):
    keys = ["Name", "Term"] if "Name" in res.res2d else ["Term"]
    return res.res2d.set_index(keys)["ES"].astype(float).sort_index()


def _expression():
    values = np.random.default_rng(1).lognormal(2, 0.2, (200, 10))
    values[:20, :5] *= 4
    return pd.DataFrame(values, index=GENES, columns=[f"x{i}" for i in range(10)])


def _assert_negated(run):
    np.testing.assert_allclose(_es(run(ascending=True)), -_es(run(ascending=False)))


@pytest.mark.parametrize("permutation_num", [0, 10])
@pytest.mark.parametrize("correl_norm_type", ["rank", "symrank", "zscore"])
def test_ssgsea_ascending(correl_norm_type, permutation_num):
    _assert_negated(
        lambda ascending: gp.ssgsea(
            _expression(),
            GENE_SETS,
            correl_norm_type=correl_norm_type,
            permutation_num=permutation_num,
            ascending=ascending,
            **KW,
        )
    )


def test_gsea_phenotype_ascending():
    _assert_negated(
        lambda ascending: gp.gsea(
            _expression(),
            GENE_SETS,
            ["T"] * 5 + ["C"] * 5,
            permutation_num=20,
            permutation_type="phenotype",
            ascending=ascending,
            **KW,
        )
    )


def _rankings():
    values = np.random.default_rng(2).normal(size=(200, 2))
    return pd.DataFrame(values, index=GENES, columns=["r1", "r2"])


def test_prerank_columns_ascending():
    _assert_negated(lambda ascending: gp.prerank(_rankings(), GENE_SETS, permutation_num=20, ascending=ascending, **KW))


def test_prerank_columns_keep_input_order():
    rnk = _rankings()
    res = _es(gp.prerank(rnk, GENE_SETS, permutation_num=20, ascending=None, **KW))
    for column in rnk:
        single = _es(gp.prerank(rnk[column], GENE_SETS, permutation_num=20, ascending=None, **KW))
        np.testing.assert_allclose(res[column], single)

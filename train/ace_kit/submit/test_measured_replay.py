import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from ace_guarded import graph_bridge, graph_challenge, graph_harvest_order, guarded_order, rescue_second
from ace_v14_ext import distinct_hit_indices, mass_adjusted_scores
from evaluate_measured_replay import evaluate, paired_stats, rank
from prepare_measured_replay import ROOT, independent_catalog, retrieve
from replay_pubchem import assess
from score_measured_replay import shortlist


def raw_scores():
    return dict(fc2=[0., 2., -1.], **{
        f"{f}_{name}": [0., 2., -1.]
        for f in ("spec2fp", "ultrams", "dreams") for name in ("bz", "cos")})


class TestMeasuredReplay(unittest.TestCase):
    def test_union_does_not_force_truth(self):
        sys.path.insert(0, str(ROOT / "research_recall_550"))
        import exp3_stage3_worker as worker
        data = pd.DataFrame({col: np.arange(105) for col in (
            "fpn_0leak_z", "v4g_0leak_pop_full", "fp3_fused", "msalign_4v_z",
            "s1_4way_msal_0leak", "s1_4way_msal_pop_0leak")})
        data["molecule_id"] = "m"
        data["val_name"] = "val_enveda_np"
        data["is_true"] = data.index == 0
        with tempfile.TemporaryDirectory() as tmp, patch.object(worker, "SHARD_DIR", Path(tmp)):
            data.to_parquet(Path(tmp) / "union_pool.parquet")
            result = worker.build_union_pool(data)
            self.assertEqual(len(result), 100)
            self.assertFalse(result.is_true.any())

    def test_mass_search_excludes_train_only_and_keeps_empty_queries(self):
        data = pd.DataFrame(dict(exact_mass=[100., 100., 100., 100.002], train_fold=[0, 1, 0, 2],
                                 in_np_table=[False]*4, in_coconut=[False, False, True, False]))
        found = dict(retrieve(independent_catalog(data), {"a": 100., "b": 200., "c": np.nan}))
        self.assertEqual(found["a"].index.tolist(), [1, 2])
        self.assertTrue(found["b"].empty and found["c"].empty)

    def test_empty_and_missing_are_zero(self):
        q = pd.DataFrame(dict(molecule_id=["a", "b"], panel="p", mode="dual", mass=100.))
        pool = pd.DataFrame(dict(molecule_id=["a"]*3, canon_ik14=["x", "y", "z"],
                                 canon_formula="F", **raw_scores()))
        scored = evaluate(q, pool, pool, {"a": "other", "b": "missing"})
        self.assertEqual(len(scored), 2)
        self.assertFalse(scored.retrieved.any())
        self.assertEqual(scored.guarded.sum(), 0.)
        self.assertEqual(rank(list(range(26)), 25), 0)
        self.assertEqual(rank(list(range(26)), 24), 25)

    def test_deterministic_ties(self):
        pool = pd.DataFrame(dict(molecule_id="a", canon_ik14=["C", "B", "A"], fpnet_bz=0.,
                                 pcl_lsid=0., pcl_lpmid=0., in_np_table=True,
                                 in_coconut=False, train_fold=0))
        for _, top in shortlist(pool):
            self.assertEqual(top.canon_ik14.tolist(), ["A", "B", "C"])

    def test_promotions(self):
        raw = raw_scores()
        self.assertEqual(guarded_order(["F"]*3, raw, 310., .7), [1, 0, 2])
        self.assertEqual(guarded_order(["F"]*3, raw, 310., .8), [0, 1, 2])
        self.assertEqual(guarded_order(["F"]*3, raw, 310., .7, True), [0, 1, 2])
        self.assertEqual(guarded_order(["X", "F", "F"], raw, 310., .7), [0, 1, 2])
        raw["fc2"][1] = np.nan
        self.assertEqual(guarded_order(["F"]*3, raw, 310., .7), [0, 1, 2])

    def test_mass_prior_and_graph(self):
        scores = mass_adjusted_scores(np.zeros(3), np.zeros(3), [100., 100.0005, 99.9995], 100.)
        self.assertGreater(scores[0], scores[1])
        self.assertAlmostEqual(scores[1], scores[2])
        self.assertEqual(graph_harvest_order(scores, [0., np.nan, 1.]).tolist(), [0, 1, 2])
        self.assertEqual(sorted(graph_harvest_order(scores, [1., 3., 0.])), [0, 1, 2])

    def test_novel_only_library_shield_and_rank_one(self):
        anchor = [str(i) for i in range(25)]
        for candidate, scores, lib in (("x", [1., .7], 0.), ("1", [4., 2.], 0.),
                                       ("x", [3., 1.], .8), ("x", [3., np.nan], 0.)):
            self.assertEqual(rescue_second(anchor, candidate, scores, lib), anchor)
        self.assertEqual(rescue_second(anchor, "x", [2., 1.], .7), ["0", "x", *anchor[1:24]])

    def test_dedup_before_cutoff(self):
        scores = np.array([3., 4., 4., 2., -np.inf, 2.])
        keys = np.array([b"A", b"A", b"A", b"B", b"C", b"D"])
        self.assertEqual(distinct_hit_indices(scores, keys, 2).tolist(), [1, 3])
        self.assertEqual(distinct_hit_indices(scores, keys, 40).tolist(), [1, 3, 5])

    def test_graph_challenge_requires_incumbent_and_unshielded_query(self):
        candidates = ["A", "B", "C"]
        raw = [1., 3., 0.]
        graph = [0., 4., 1.]
        for anchor, lib in [(["X", "B"], .4), (["A", "C"], .8), (["A"], np.nan)]:
            self.assertEqual(graph_challenge(anchor, candidates, raw, graph, lib), anchor)
        self.assertEqual(graph_challenge(["A", "C"], candidates, raw, graph, .4), ["B", "A", "C"])
        self.assertEqual(graph_challenge(["A", "B"], candidates, raw, graph, .4), ["B", "A"])

    def test_bridge_aligns_by_key_and_protects_missing_evidence(self):
        original = ["A", "Z", "B", "C"]
        keys = ["C", "A", "B"]
        h, g = [0., 2., 3.], [-1., -2., 4.]
        result = graph_bridge(original, keys, h, g, .4)
        self.assertEqual(result[0], "B")
        self.assertEqual(result[1], "Z")
        self.assertEqual(sorted(result), sorted(original))
        self.assertEqual(graph_bridge(original, keys, h, g, .8), original)
        self.assertEqual(graph_bridge(original, keys, h, g, .3, [1., 11., 2.]), original)
        self.assertEqual(graph_bridge(original, keys, h, g, .3, [1., 1., 2.]), result)
        self.assertEqual(graph_bridge(["Z", "A", "B"], keys, h, g, .3, [1., 2., 3.]),
                         ["Z", "A", "B"])
        self.assertEqual(graph_bridge(original, keys, h, [0., np.nan, 1.], .4), original)
        self.assertEqual(graph_bridge(["Z", "A", "B"], keys, h, g, .4)[0], "Z")
        self.assertEqual(graph_bridge([], keys, h, g, .4), [])

    def test_notebook_payload_dry_run_and_live_on_temporary_submission(self):
        import json
        from build_mass_rescue import HERE, NAME
        path = HERE / "build" / NAME / (NAME + ".ipynb")
        if not path.exists():
            self.skipTest("Build local challenger first")
        source = "".join(json.loads(path.read_text())["cells"][-2]["source"])
        ns = {}
        exec(source.split("_rescue_live =")[0], ns)
        payload = ns["_rescue_ns"]
        entries = [{"smiles": "CCCC", "harv_score": 2.}, {"smiles": "CC", "harv_score": 1.}]
        audit = dict(status="ok", n_mols_scanned=1, n_mols_empty_window=0)
        payload["scan_pubchem_fpi_readonly_v14b"] = lambda *a, **k: ({"a": entries}, audit)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            z = np.arange(10226, dtype=np.float32)
            state = {k: {"a": z} for k in ("z_s2_cal", "z_ul_cal", "z_dr_cal")}
            state["mol_mass"] = {"a": 300.}
            np.savez(path / "analog_logits.npz", keys=["a"], ab=z[None], f0=z[None])
            pd.DataFrame(dict(molecule_id=["a"], library_max=[.2])).to_parquet(
                path / "frozen_candidate_evidence.parquet")
            sub = path / "submission.csv"
            sub.write_text("molecule_id,smiles\na,CC;CCC\n")
            original = sub.read_bytes()
            result = payload["apply_rescue"](path, state, {}, False, 200)
            self.assertEqual(result["changed"], ["a"])
            self.assertEqual(sub.read_bytes(), original)
            payload["apply_rescue"](path, state, {}, True, 200)
            self.assertEqual(pd.read_csv(sub).smiles.tolist(), ["CC;CCCC;CCC"])

    def test_index_membership_is_not_shortlist_recall(self):
        q = pd.DataFrame(dict(molecule_id=["a", "b", "c"], panel="p", mode="pos",
                              mass=[100., 100., 200.]))
        df = pd.DataFrame(dict(molecule_id=["a"]*3, variant="primary", rank=[1, 2, 3],
                               canon_ik14=["X", "X", "Y"]))
        scores = assess(q, df, {"a": "Y", "b": "X", "c": "Z"},
                        np.array([100., 100.]), np.array([b"X", b"Y"]))
        self.assertEqual(scores.raw_match.tolist(), [True, True, False])
        self.assertEqual(scores.primary.tolist(), [.5, 0., 0.])
        self.assertEqual(scores.mass.sum(), 0.)

    def test_paired_stats_counts_losses(self):
        s = paired_stats([1., 0., 0.], [.5, .25, 0.], np.array([True, True, True]))
        self.assertAlmostEqual(s["delta"], -.25 / 3)
        self.assertEqual((s["wins"], s["losses"], s["neutral_changes"]), (1, 1, 1))


if __name__ == "__main__":
    unittest.main()

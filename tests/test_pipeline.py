"""NYC pipeline tests. Run: python -m unittest discover -s tests -v

Covers the leakage guarantees the viva will ask about, that the saved models reproduce the
reported test predictions, and that the web API handles good and bad input.
(Structure follows Hemant Jagnani's Ames test suite.)
"""
import io
import json
import unittest

import numpy as np
import pandas as pd

from src import inference
from src.config import MODELS_DIR, REPORTS_DIR, TRAIN_END, VAL_END
from src.features import FEATURES, load_dataset, split
from src.train import EXTRA


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = load_dataset()
        cls.tr, cls.va, cls.te = split(cls.df)

    def test_split_is_chronological_and_disjoint(self):
        self.assertLessEqual(self.tr["sale_date"].max(), pd.Period(TRAIN_END, "M").to_timestamp("M"))
        self.assertGreater(self.va["sale_date"].min(), self.tr["sale_date"].max())
        self.assertGreater(self.te["sale_date"].min(), pd.Period(VAL_END, "M").to_timestamp("M"))
        self.assertTrue(self.tr.index.intersection(self.te.index).empty)
        self.assertGreaterEqual(len(self.df), 100_000)
        self.assertGreaterEqual(len(FEATURES), 50)

    def test_past_sales_features_are_frozen_after_training_period(self):
        after = pd.concat([self.va, self.te])
        for keys, col in [(["neighborhood", "ptype"], "lvl_nbhd_logprice"),
                          (["borough", "zip_code", "ptype"], "lvl_zip_logprice"),
                          (["bbl", "ptype"], "bldg_logprice")]:
            with self.subTest(feature=col):
                self.assertLessEqual(after.groupby(keys)[col].nunique().max(), 1)

    def test_building_level_never_sees_own_or_later_sales(self):
        tr = self.tr.sort_values("sale_date")
        first = tr.groupby(["bbl", "ptype"]).head(1)        # first sale in each building
        self.assertTrue(first["bldg_logprice"].isna().all())

    def test_saved_models_reproduce_reported_test_predictions(self):
        ref = pd.read_parquet(REPORTS_DIR / "test_predictions.parquet")
        rows = self.te.loc[ref.index[:1500]]
        for name, pipe in inference.models().items():
            with self.subTest(model=name):
                pred = np.exp(pipe.predict(rows[FEATURES + EXTRA]))
                np.testing.assert_allclose(pred, ref.loc[rows.index, name], rtol=1e-5)

    def test_ensemble_weights_are_a_convex_combination(self):
        w = json.loads((MODELS_DIR / "metadata.json").read_text(encoding="utf-8"))["ensemble_weights"]
        self.assertAlmostEqual(sum(w.values()), 1.0, places=6)
        self.assertTrue(all(v >= 0 for v in w.values()))

    def test_build_row_has_every_feature_for_house_and_apartment(self):
        lot = inference.lots().iloc[0]
        for cls, extra in [("1-family", {"gross_square_feet": 1800}), ("Condo elevator", {"unit_floor": 5})]:
            with self.subTest(cls=cls):
                X = inference.build_row(int(lot["bbl"]), {"class_name": cls, **extra})
                self.assertTrue(set(FEATURES) <= set(X.columns))
                p = inference.predict_all(X)
                self.assertTrue(all(np.isfinite(v) and v > 0 for v in p.values()))


class ApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from fastapi.testclient import TestClient
        from webapp.server import app
        cls.c = TestClient(app)

    def test_predict_and_unknown_lot(self):
        bbl = self.c.get("/api/featured").json()[0]["bbl"]
        r = self.c.post("/api/predict", json={"bbl": bbl, "observed_price": 500000})
        self.assertEqual(r.status_code, 200)
        j = r.json()
        self.assertLess(j["low"], j["price"])
        self.assertLess(j["price"], j["high"])
        self.assertIsNotNone(j["verdict"])
        self.assertEqual(self.c.post("/api/predict", json={"bbl": 1}).status_code, 404)

    def test_batch_rejects_bad_files_and_accepts_template(self):
        bad = self.c.post("/api/batch", files={"file": ("x.csv", io.BytesIO(b"foo\n1\n"), "text/csv")})
        self.assertEqual(bad.status_code, 400)
        tpl = self.c.get("/api/template.csv").content
        ok = self.c.post("/api/batch", files={"file": ("t.csv", io.BytesIO(tpl), "text/csv")})
        self.assertEqual(ok.status_code, 200)
        self.assertGreater(ok.json()["n"], 0)


if __name__ == "__main__":
    unittest.main()

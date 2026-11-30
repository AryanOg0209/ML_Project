import unittest

import numpy as np
import pandas as pd

from src import inference
from src.config import REPORTS_DIR
from src.data import featurize, get_data


class PipelineTests(unittest.TestCase):
    def test_topk_full_feature_control_matches_group_ablation(self):
        legacy_reports = REPORTS_DIR / "ames_legacy"
        groups = pd.read_csv(legacy_reports / "ablation_groups.csv").set_index("Model")
        topk = pd.read_csv(legacy_reports / "ablation_topk.csv").set_index("Model")
        control = groups.loc[groups.Config == "All features"].drop(columns="Config")
        full = topk.loc[topk.Config == topk.Config.max()].drop(columns="Config")
        pd.testing.assert_frame_equal(control.sort_index(), full.sort_index())

    def test_saved_models_reproduce_held_out_batch(self):
        train, test, _, _, raw = get_data()
        self.assertTrue(train.index.intersection(test.index).empty)
        reference = pd.read_csv(REPORTS_DIR / "ames_legacy" / "test_predictions.csv", index_col=0)
        self.assertEqual(set(reference.index), set(test.index))
        rows = raw.loc[reference.index]
        np.testing.assert_allclose(rows.SalePrice, reference.y_true)
        names = list(inference.models())
        output, missing = inference.predict_frame(rows, names)
        self.assertEqual(missing, [])
        for name in names:
            with self.subTest(model=name):
                # Batch prices are rounded to dollars. XGBoost predicts in float32.
                np.testing.assert_allclose(output[f"pred_{name}"], reference[name],
                                           rtol=1e-7, atol=0.5)

    def test_integer_dwelling_class_survives_float_csv_and_ui_inputs(self):
        row = inference.make_house({"MSSubClass": 50.0})
        features = featurize(pd.DataFrame([row]))
        self.assertEqual(features.at[0, "MSSubClass"], "50")

    def test_what_if_matches_estimator_for_living_area_and_garage(self):
        model = "Ridge (baseline)"
        floors = {"1stFlrSF": 900, "2ndFlrSF": 500, "LowQualFinSF": 100}
        house = inference.make_house({**floors, "GarageCars": 0})
        for feature, value, overrides in [
            ("GarageCars", 2, {**floors, "GarageCars": 2}),
            ("GrLivArea", 3000, {**{k: 2 * v for k, v in floors.items()}, "GarageCars": 0}),
        ]:
            with self.subTest(feature=feature):
                expected = inference.predict_all(inference.make_house(overrides))[model]
                actual = inference.what_if(house, feature, [value], [model])[model][0]
                self.assertAlmostEqual(expected, actual, places=6)
        self.assertAlmostEqual(inference.make_house({"GrLivArea": 1500})["GrLivArea"], 1500)

    def test_invalid_uploads_and_houses(self):
        for price in [0, -1, np.inf, "invalid"]:
            with self.subTest(price=price), self.assertRaises(ValueError):
                inference.predict_frame(pd.DataFrame({"OverallQual": [6], "SalePrice": [price]}), [])
        with self.assertRaises(ValueError):
            inference.predict_frame(pd.DataFrame({"unrelated": [1]}), [])
        with self.assertRaises(ValueError):
            inference.make_house({"1stFlrSF": 0, "2ndFlrSF": 0, "LowQualFinSF": 0})

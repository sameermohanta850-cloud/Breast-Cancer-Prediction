from unittest.mock import patch

import numpy as np
from django.test import TestCase
from django.urls import reverse

from .ml_service import SAMPLE_PROFILES, encode_features, load_breast_cancer_model, predict_recurrence
from .models import BreastCancerPrediction


class _DummyRegressor:
    n_features_in_ = 9

    def __init__(self, output=0.25):
        self.output = output

    def predict(self, X):
        return np.array([self.output for _ in range(len(X))])


class _DummyClassifier:
    n_features_in_ = 9

    def predict(self, X):
        return np.array([1 for _ in range(len(X))])

    def predict_proba(self, X):
        return np.array([[0.22, 0.78] for _ in range(len(X))])


class MLServiceTests(TestCase):
    def test_encode_matches_notebook_rows(self):
        vec_0, _ = encode_features(SAMPLE_PROFILES["low"])
        self.assertEqual(vec_0, [2, 2, 3, 0, 0, 2, 1, 4, 0])

        row_283 = {
            "age": "40-49",
            "menopause": "ge40",
            "tumor_size": "30-34",
            "inv_nodes": "3-5",
            "node_caps": "no",
            "deg_malig": "3",
            "breast": "left",
            "breast_quad": "left_low",
            "irradiat": "no",
        }
        vec_283, _ = encode_features(row_283)
        self.assertEqual(vec_283, [2, 0, 5, 4, 0, 3, 0, 1, 0])

    def test_encode_rejects_invalid_value(self):
        bad = dict(SAMPLE_PROFILES["low"])
        bad["deg_malig"] = "5"
        with self.assertRaises(ValueError):
            encode_features(bad)

    def test_predict_recurrence_regressor_and_classifier(self):
        res_low = predict_recurrence(SAMPLE_PROFILES["low"], model=_DummyRegressor(0.24))
        self.assertFalse(res_low["is_recurrence"])
        self.assertEqual(res_low["label"], "No Recurrence Events")
        self.assertEqual(res_low["risk_percent"], 24.0)

        res_high = predict_recurrence(SAMPLE_PROFILES["high"], model=_DummyClassifier())
        self.assertTrue(res_high["is_recurrence"])
        self.assertEqual(res_high["label"], "Recurrence Events")
        self.assertEqual(res_high["risk_percent"], 78.0)

    def test_feature_mismatch_handled_gracefully(self):
        model, status = load_breast_cancer_model()
        if model is None:
            self.assertFalse(status["ready"])
            self.assertIn("4 features", status["error"])


class FrontPagesTests(TestCase):
    def test_pages_render(self):
        self.assertEqual(self.client.get(reverse("home")).status_code, 200)
        self.assertEqual(self.client.get(reverse("history")).status_code, 200)
        self.assertEqual(self.client.get(reverse("predict")).status_code, 302)

    def test_predict_post_renders_result_and_saves_history(self):
        dummy = _DummyRegressor(0.68)
        dummy_status = {
            "ready": True,
            "path": "trained_algo.pkl",
            "filename": "trained_algo.pkl",
            "model_type": "GradientBoostingRegressor",
            "error": None,
        }
        with patch("Predict.views.load_breast_cancer_model", return_value=(dummy, dummy_status)):
            resp = self.client.post(reverse("predict"), data=SAMPLE_PROFILES["high"])
            self.assertEqual(resp.status_code, 200)
            self.assertContains(resp, "Recurrence Events")
            self.assertEqual(BreastCancerPrediction.objects.count(), 1)

        pred = BreastCancerPrediction.objects.first()
        self.assertTrue(pred.is_recurrence)

        hist_resp = self.client.get(reverse("history"))
        self.assertEqual(hist_resp.status_code, 200)
        self.assertContains(hist_resp, "Recurrence Events")

        del_resp = self.client.post(reverse("delete_prediction", args=[pred.pk]))
        self.assertEqual(del_resp.status_code, 302)
        self.assertEqual(BreastCancerPrediction.objects.count(), 0)

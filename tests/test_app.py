import unittest
import app as flask_app


class TransactionAppTests(unittest.TestCase):
    def setUp(self):
        self.client = flask_app.app.test_client()
        self.valid_payload = {
            "timestamp": "2025-03-25T09:19",
            "amount": 500,
            "merchant_category": "Groceries",
            "device_type": "Android",
            "distance_from_home": 0.75,
            "avg_spending_habit": 100,
            "is_weekend": False,
            "is_night_transaction": False,
        }

    def test_index_and_comparison_pages_render(self):
        res_index = self.client.get("/")
        self.assertEqual(res_index.status_code, 200)
        self.assertIn(b"Suspicious Transaction Detection", res_index.data)

        res_cmp = self.client.get("/model-comparison")
        self.assertEqual(res_cmp.status_code, 200)
        self.assertIn(b"Four models.", res_cmp.data)

    def test_predict_valid_payload(self):
        res = self.client.post("/predict", json=self.valid_payload)
        self.assertEqual(res.status_code, 200)
        body = res.get_json()
        self.assertIn(body["prediction"], ("Normal", "Suspicious"))
        self.assertAlmostEqual(
            body["fraud_probability"] + body["normal_probability"], 100.0, places=1
        )

    def test_predict_rejects_malformed_or_non_dict_json(self):
        res_bad_json = self.client.post(
            "/predict", data="{bad json", content_type="application/json"
        )
        self.assertEqual(res_bad_json.status_code, 400)
        self.assertIn("error", res_bad_json.get_json())

        res_list = self.client.post("/predict", json=[1, 2, 3])
        self.assertEqual(res_list.status_code, 400)
        self.assertIn("error", res_list.get_json())

    def test_predict_rejects_non_finite_and_out_of_range_numbers(self):
        for bad_amount in ("NaN", "inf", "-inf", True, 0.5, 9000.0):
            payload = {**self.valid_payload, "amount": bad_amount}
            res = self.client.post("/predict", json=payload)
            self.assertEqual(res.status_code, 400, f"Expected 400 for amount={bad_amount!r}")

    def test_predict_parses_boolean_flags_strictly(self):
        payload_false_str = {**self.valid_payload, "is_weekend": "false", "is_night_transaction": "0"}
        res_ok = self.client.post("/predict", json=payload_false_str)
        self.assertEqual(res_ok.status_code, 200)

        payload_true_bool = {**self.valid_payload, "is_weekend": False, "is_night_transaction": False}
        res_ref = self.client.post("/predict", json=payload_true_bool)
        self.assertEqual(res_ok.get_json(), res_ref.get_json())

        payload_invalid_flag = {**self.valid_payload, "is_weekend": "maybe"}
        res_bad = self.client.post("/predict", json=payload_invalid_flag)
        self.assertEqual(res_bad.status_code, 400)

    def test_predict_rejects_invalid_categories_and_timestamp(self):
        res_cat = self.client.post(
            "/predict", json={**self.valid_payload, "merchant_category": "Invalid"}
        )
        self.assertEqual(res_cat.status_code, 400)

        res_dev = self.client.post(
            "/predict", json={**self.valid_payload, "device_type": "Desktop"}
        )
        self.assertEqual(res_dev.status_code, 400)

        res_ts = self.client.post(
            "/predict", json={**self.valid_payload, "timestamp": "not-a-date"}
        )
        self.assertEqual(res_ts.status_code, 400)


if __name__ == "__main__":
    unittest.main()

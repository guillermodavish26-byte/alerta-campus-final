"""Pruebas funcionales sin desplegar servicios externos."""
import io
import os
import unittest
from unittest.mock import patch

import api
from agente import coordinar


class FixedClassifier:
    def __init__(self, label, confidence=.91):
        self.label = label
        self.confidence = confidence

    def predict(self, _items):
        return [self.label]

    def predict_proba(self, _items):
        if self.confidence >= .5:
            return [[self.confidence, 1 - self.confidence]]
        return [[self.confidence] * 5]


class AgentTests(unittest.TestCase):
    def test_emergency_overrides_visual_intent(self):
        got = coordinar("Hay peligro e incendio, quiero revisar esta foto",
                        FixedClassifier("consulta_visual"))
        self.assertEqual(got["intent"], "emergencia")
        self.assertEqual(got["route"], "emergency_override")
        self.assertIn("911", got["reply"])

    def test_nine_intentions_route(self):
        labels = ["saludo", "emergencia", "extorsion", "reporte", "prevencion",
                  "apoyo", "privacidad", "despedida", "consulta_visual"]
        for label in labels:
            if label == "emergencia":
                result = coordinar("incendio en el edificio", FixedClassifier(label))
            else:
                result = coordinar("consulta de ejemplo", FixedClassifier(label))
            self.assertEqual(result["intent"], label)

    def test_low_confidence_falls_back(self):
        got = coordinar("frase ambigua", FixedClassifier("apoyo", .2))
        self.assertEqual(got["intent"], "desconocido")
        self.assertEqual(got["route"], "fallback")

    def test_visual_asks_for_image(self):
        got = coordinar("¿Cómo está la luz?", FixedClassifier("consulta_visual"))
        self.assertEqual(got["route"], "visual_opt_in")
        self.assertIsNone(got["visual"])
        self.assertIn("adjunta", got["reply"])


class ApiTests(unittest.TestCase):
    def setUp(self):
        api._text_model = None
        api._visual_model = None
        api.app.config["TESTING"] = True
        self.client = api.app.test_client()

    def test_health_has_model_status(self):
        result = self.client.get("/health")
        self.assertEqual(result.status_code, 200)
        self.assertFalse(result.json["visual_model"])

    def test_chat_rejects_missing_text(self):
        self.assertEqual(self.client.post("/api/v1/chat", json={}).status_code, 400)

    def test_chat_rejects_empty_and_long_messages(self):
        self.assertEqual(self.client.post("/api/v1/chat", json={"message": "  "}).status_code, 400)
        self.assertEqual(self.client.post("/api/v1/chat", json={"message": "x" * 2001}).status_code, 400)

    def test_chat_emergency_response(self):
        result = self.client.post("/api/v1/chat", json={"message": "Hay un incendio y peligro"})
        self.assertEqual(result.status_code, 200)
        self.assertEqual(result.json["intent"], "emergencia")
        self.assertIn("911", result.json["reply"])

    def test_image_rejects_missing_and_unsupported_format(self):
        self.assertEqual(self.client.post("/api/v1/image").status_code, 400)
        result = self.client.post("/api/v1/image", data={"image": (io.BytesIO(b"x"), "a.gif", "image/gif")})
        self.assertEqual(result.status_code, 415)

    def test_image_reports_disabled_classifier_without_predicting(self):
        result = self.client.post("/api/v1/image", data={
            "image": (io.BytesIO(b"not retained"), "a.jpg", "image/jpeg")})
        self.assertEqual(result.status_code, 503)

    def test_api_token_is_required_when_configured(self):
        with patch.dict(os.environ, {"API_TOKEN": "test-secret"}):
            denied = self.client.post("/api/v1/chat", json={"message": "hola"})
            allowed = self.client.post("/api/v1/chat", json={"message": "hola"},
                                       headers={"X-API-Token": "test-secret"})
        self.assertEqual(denied.status_code, 401)
        self.assertEqual(allowed.status_code, 200)

    def test_metrics_are_aggregate_only(self):
        result = self.client.get("/metrics")
        self.assertEqual(result.status_code, 200)
        self.assertNotIn("message", result.json)


if __name__ == "__main__":
    unittest.main(verbosity=2)

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from trust_auditor.api.app import app
from trust_auditor.api.schemas import AuditRequest


def test_health_check():
    with TestClient(app) as client:
        response = client.get("/health")
        assert response.status_code == 200
        assert response.json() == {"status": "ok"}


def test_audit_request_rejects_both_fields():
    with pytest.raises(ValidationError, match="not both"):
        AuditRequest(prediction_input={"age": 30}, test_index=0)


def test_audit_request_allows_test_index_only():
    request = AuditRequest(test_index=3)
    assert request.test_index == 3
    assert request.prediction_input is None


def test_audit_request_allows_neither():
    request = AuditRequest()
    assert request.test_index is None
    assert request.prediction_input is None

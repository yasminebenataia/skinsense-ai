import os
import tempfile
from pathlib import Path

# Variables d'environnement AVANT l'import de l'app
_tmp = tempfile.mkdtemp()
os.environ["DATABASE_URL"] = f"sqlite:///{Path(_tmp) / 'test.db'}"
os.environ["UPLOAD_DIR"] = str(Path(_tmp) / "uploads")
os.environ["SECRET_KEY"] = "test-secret"
os.environ["MODEL_PATH"] = "models/absent.keras"
os.environ["CONCERNS_MODEL_PATH"] = "models/absent2.keras"

import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture(scope="session")
def client():
    with TestClient(app) as c:
        yield c

import io

from PIL import Image


def _jpeg(color=(200, 150, 130)):
    buf = io.BytesIO()
    Image.new("RGB", (120, 120), color).save(buf, "JPEG")
    return buf.getvalue()


def _auth(client, email="may@test.com"):
    r = client.post("/api/auth/register", json={"name": "May", "email": email, "password": "secret1"})
    assert r.status_code == 201, r.text
    return {"Authorization": f"Bearer {r.json()['token']}"}


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_register_login_me(client):
    h = _auth(client)
    assert client.post("/api/auth/register", json={"name": "X", "email": "may@test.com", "password": "secret1"}).status_code == 409
    assert client.post("/api/auth/login", json={"email": "may@test.com", "password": "bad-pass"}).status_code == 401
    r = client.post("/api/auth/login", json={"email": "MAY@test.com", "password": "secret1"})
    assert r.status_code == 200 and r.json()["user"]["name"] == "May"
    assert client.get("/api/auth/me", headers=h).json()["email"] == "may@test.com"
    assert client.get("/api/auth/me").status_code == 401


def test_preferences(client):
    h = _auth(client, "p@test.com")
    assert client.get("/api/preferences", headers=h).json()["goals"] == []
    body = {"goals": ["imperfections"], "texture": "gel", "budget": "mid", "sensitivities": ["sans_parfum"], "avoid": "parfum"}
    assert client.put("/api/preferences", json=body, headers=h).status_code == 200
    assert client.get("/api/preferences", headers=h).json()["texture"] == "gel"


def test_analyze_flow(client):
    h = _auth(client, "a@test.com")
    prefs = '{"goals":["imperfections"],"texture":"gel","budget":"mid","sensitivities":["sans_parfum"],"avoid":"parfum"}'
    files = [("files", (f"f{i}.jpg", _jpeg((200 + i, 150, 130)), "image/jpeg")) for i in range(3)]
    r = client.post("/api/analyze", files=files, data={"preferences": prefs}, headers=h)
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["skinType"]["id"] in {"oily", "normal", "dry"} and d["skinType"]["label"]
    assert 1 <= len(d["concerns"]) <= 5
    assert isinstance(d["simulated"], bool)
    if d["simulated"]:
        assert d["notice"]
    recs = d["recommendations"]
    assert isinstance(recs, list)
    assert recs
    assert recs == sorted(recs, key=lambda x: -x["score"])
    assert all("price" not in p for p in recs)
    assert all("Parfum" not in p["ingredients"] for p in recs)  # ingrédient à éviter filtré
    # déterministe : mêmes photos -> même résultat
    r2 = client.post("/api/analyze", files=files, data={"preferences": prefs}, headers=h).json()
    assert r2["skinType"] == d["skinType"] and r2["concerns"] == d["concerns"]
    # historique + lecture + suppression
    hist = client.get("/api/analyses", headers=h).json()
    assert len(hist) == 2
    assert client.get(f"/api/analyses/{d['id']}", headers=h).json()["id"] == d["id"]
    assert client.delete(f"/api/analyses/{d['id']}", headers=h).status_code == 204
    assert client.get(f"/api/analyses/{d['id']}", headers=h).status_code == 404


def test_analyze_validation(client):
    h = _auth(client, "v@test.com")
    assert client.post("/api/analyze", headers=h).status_code == 422  # pas de fichier
    bad = [("files", ("x.jpg", b"pas une image", "image/jpeg"))]
    assert client.post("/api/analyze", files=bad, headers=h).status_code == 422
    ok = [("files", ("x.jpg", _jpeg(), "image/jpeg"))]
    assert client.post("/api/analyze", files=ok).status_code == 401  # sans token
    assert client.post("/api/analyze", files=ok, data={"preferences": "{pas du json"}, headers=h).status_code == 422


def test_isolation_and_favorites(client):
    h1, h2 = _auth(client, "u1@test.com"), _auth(client, "u2@test.com")
    ok = [("files", ("x.jpg", _jpeg(), "image/jpeg"))]
    aid = client.post("/api/analyze", files=ok, headers=h1).json()["id"]
    assert client.get(f"/api/analyses/{aid}", headers=h2).status_code == 404  # pas d'accès croisé
    products = client.get("/api/products").json()
    assert len(products) > 0
    product_id = products[0]["id"]
    assert client.post(f"/api/favorites/{product_id}", headers=h1).json() == [product_id]
    assert client.post(f"/api/favorites/{product_id}", headers=h1).json() == []
    assert client.post("/api/favorites/zzz", headers=h1).status_code == 404

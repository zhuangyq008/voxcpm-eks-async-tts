import json

from mkv_common.envelope import error_response, ok_response, redirect_response


def test_ok_response_shape():
    resp = ok_response({"job_id": "x"}, status=202)
    assert resp["statusCode"] == 202
    assert resp["headers"]["Content-Type"] == "application/json"
    body = json.loads(resp["body"])
    assert body == {"success": True, "data": {"job_id": "x"}, "error": None}


def test_error_response_shape():
    resp = error_response("bad input", status=400)
    body = json.loads(resp["body"])
    assert resp["statusCode"] == 400
    assert body == {"success": False, "data": None, "error": "bad input"}


def test_unicode_preserved():
    body = json.loads(ok_response({"t": "你好"})["body"])
    assert body["data"]["t"] == "你好"


def test_redirect_response():
    resp = redirect_response("https://example.com/x")
    assert resp["statusCode"] == 302
    assert resp["headers"]["Location"] == "https://example.com/x"
    assert resp["headers"]["Cache-Control"] == "no-store"

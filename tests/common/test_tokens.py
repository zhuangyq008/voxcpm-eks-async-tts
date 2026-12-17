from mkv_common.tokens import TOKEN_RE, generate_download_token, hash_token, verify_token


def test_generated_token_matches_hash():
    token, digest = generate_download_token()
    assert TOKEN_RE.fullmatch(token)
    assert digest == hash_token(token)
    assert verify_token(token, digest)


def test_tokens_are_unique():
    assert generate_download_token()[0] != generate_download_token()[0]


def test_verify_rejects_wrong_or_malformed():
    token, digest = generate_download_token()
    other, _ = generate_download_token()
    assert not verify_token(other, digest)
    assert not verify_token("short", digest)
    assert not verify_token(token, None)
    assert not verify_token(None, digest)

from alambique.curation.scrub import scrub_messages, scrub_text


def test_redacts_known_token_formats():
    text = (
        "use AKIAIOSFODNN7EXAMPLE and the token ghp_"
        + "a" * 36
        + " and the key sk-ant-api03-"
        + "x" * 24
    )
    clean, found = scrub_text(text)
    assert "AKIA" not in clean
    assert "ghp_" not in clean
    assert "sk-ant" not in clean
    assert found == {"aws_key": 1, "github_token": 1, "anthropic_key": 1}


def test_anthropic_key_not_double_matched_as_openai():
    clean, found = scrub_text("sk-ant-" + "b" * 24)
    assert found == {"anthropic_key": 1}
    assert clean == "<REDACTED:anthropic_key>"


def test_redacts_url_credentials_and_assignments():
    clean, _found = scrub_text(
        "postgres://admin:hunter2secret@db.local:5432/app and PASSWORD = 'correcthorsebattery'"
    )
    assert "hunter2secret" not in clean
    assert "correcthorsebattery" not in clean
    assert "PASSWORD = '<REDACTED:assignment>" in clean  # the name stays, the value goes


def test_redacts_prefixed_assignment_names():
    # DB_PASSWORD, POSTGRES_PASSWORD etc.: "_" is not a word boundary, so the compound
    # prefix must be covered explicitly (it leaked in real data)
    clean, found = scrub_text("DB_PASSWORD='Fake_pass_1234!' and POSTGRES_PASSWORD: hunter22")
    assert "Fake_pass_1234" not in clean
    assert "hunter22" not in clean
    assert "DB_PASSWORD='<REDACTED:assignment>" in clean
    assert found == {"assignment": 2}


def test_redacts_short_passwords():
    clean, _found = scrub_text("password='postgres'")  # 8 chars; it leaked in real data
    assert "postgres" not in clean


def test_redacts_apikey_prefixed_format():
    # A FAKE value built in the test: same format (33 digits + 64 hex), no real key.
    fake = "apikey_" + "1" * 33 + "_" + "ab" * 32
    clean, found = scrub_text(f"export SERVICE_KEY={fake} and later {fake}")
    assert "ab" * 32 not in clean
    assert "1" * 33 not in clean
    assert found == {"apikey_prefixed": 2}


def test_long_hex_without_prefix_is_not_a_secret():
    # template sha256s, commits: the dataset's provenance must not come out redacted.
    sha = "3e0e275a527f249670056e0078e474eadbdd007c134b4fdfae5a7b3089702814"
    clean, found = scrub_text(f"template_sha256 {sha} at commit fa5a992")
    assert sha in clean
    assert found == {}


def test_redacts_figma_and_bearer_tokens():
    # A FAKE token built at runtime (same shape as a real one), so no literal key lives in git.
    token = "figd_" + "Fake0Token1For2Tests3Only" + "-_" + "x" * 12
    clean, found = scrub_text(f"Authorization: Bearer {token}")
    assert token not in clean
    assert "Bearer" in clean  # context preserved
    assert found == {"figma_token": 1}

    clean2, found2 = scrub_text("Authorization: Bearer aBcDeF0123456789xyzq")
    assert "aBcDeF0123456789xyzq" not in clean2
    assert found2 == {"bearer_token": 1}


def test_scrub_is_idempotent():
    clean1, found1 = scrub_text("DB_PASSWORD='Fake_pass_1234!'")
    clean2, found2 = scrub_text(clean1)
    assert clean2 == clean1
    assert found1 and found2 == {}


def test_redacts_private_key_block():
    pem = "-----BEGIN RSA PRIVATE KEY-----\nMIIEow...\n-----END RSA PRIVATE KEY-----"
    clean, _found = scrub_text(f"here it is: {pem} end")
    assert clean == "here it is: <REDACTED:private_key> end"


def test_clean_text_untouched():
    text = "refactored the date parser using fromisoformat"
    clean, found = scrub_text(text)
    assert clean == text
    assert found == {}


def test_scrubs_inside_tool_blocks():
    messages = [
        {
            "role": "assistant",
            "content": [
                {
                    "type": "tool_use",
                    "id": "t1",
                    "name": "Bash",
                    "input": {"command": "export AWS_KEY=AKIAIOSFODNN7EXAMPLE && deploy"},
                }
            ],
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": "t1",
                    "content": "token: ghp_" + "c" * 36,
                    "is_error": False,
                }
            ],
        },
    ]
    clean, found = scrub_messages(messages)
    assert "AKIA" not in clean[0]["content"][0]["input"]["command"]
    assert "ghp_" not in clean[1]["content"][0]["content"]
    assert found["aws_key"] == 1 and found["github_token"] == 1

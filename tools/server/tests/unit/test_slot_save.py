import pytest
from utils import *

server = ServerPreset.tinyllama2()

TEST_SLOT_ADMIN_KEY = "slot-admin-key-for-tests"
ADMIN_HEADERS = {"Authorization": f"Bearer {TEST_SLOT_ADMIN_KEY}"}


@pytest.fixture(autouse=True)
def create_server():
    global server
    server = ServerPreset.tinyllama2()
    server.slot_save_path = "./tmp"
    server.slot_admin_key = TEST_SLOT_ADMIN_KEY
    server.temperature = 0.0


def test_slot_save_restore():
    global server
    server.start()

    # First prompt in slot 1 should be fully processed
    res = server.make_request("POST", "/completion", data={
        "prompt": "What is the capital of France?",
        "id_slot": 1,
        "cache_prompt": True,
    })
    assert res.status_code == 200
    assert match_regex("(Whiskers|Flana)+", res.body["content"])
    assert res.body["timings"]["prompt_n"] == 21  # all tokens are processed

    # Save state of slot 1
    res = server.make_request("POST", "/slots/1?action=save", data={
        "filename": "slot1.bin",
    }, headers=ADMIN_HEADERS)
    assert res.status_code == 200
    assert res.body["n_saved"] == 84

    # Since we have cache, this should only process the last tokens
    res = server.make_request("POST", "/completion", data={
        "prompt": "What is the capital of Germany?",
        "id_slot": 1,
        "cache_prompt": True,
    })
    assert res.status_code == 200
    assert match_regex("(Jack|said)+", res.body["content"])
    assert res.body["timings"]["prompt_n"] == 6  # only different part is processed

    # Loading the saved cache into slot 0
    res = server.make_request("POST", "/slots/0?action=restore", data={
        "filename": "slot1.bin",
    }, headers=ADMIN_HEADERS)
    assert res.status_code == 200
    assert res.body["n_restored"] == 84

    # Since we have cache, slot 0 should only process the last tokens
    res = server.make_request("POST", "/completion", data={
        "prompt": "What is the capital of Germany?",
        "id_slot": 0,
        "cache_prompt": True,
    })
    assert res.status_code == 200
    assert match_regex("(Jack|said)+", res.body["content"])
    assert res.body["timings"]["prompt_n"] == 6  # only different part is processed

    # For verification that slot 1 was not corrupted during slot 0 load, same thing should work
    res = server.make_request("POST", "/completion", data={
        "prompt": "What is the capital of Germany?",
        "id_slot": 1,
        "cache_prompt": True,
    })
    assert res.status_code == 200
    assert match_regex("(Jack|said)+", res.body["content"])
    assert res.body["timings"]["prompt_n"] == 1


def test_slot_erase():
    global server
    server.start()

    res = server.make_request("POST", "/completion", data={
        "prompt": "What is the capital of France?",
        "id_slot": 1,
        "cache_prompt": True,
    })
    assert res.status_code == 200
    assert match_regex("(Whiskers|Flana)+", res.body["content"])
    assert res.body["timings"]["prompt_n"] == 21  # all tokens are processed

    # erase slot 1
    res = server.make_request("POST", "/slots/1?action=erase", headers=ADMIN_HEADERS)
    assert res.status_code == 200

    # re-run the same prompt, it should process all tokens again
    res = server.make_request("POST", "/completion", data={
        "prompt": "What is the capital of France?",
        "id_slot": 1,
        "cache_prompt": True,
    })
    assert res.status_code == 200
    assert match_regex("(Whiskers|Flana)+", res.body["content"])
    assert res.body["timings"]["prompt_n"] == 21  # all tokens are processed


SLOT_ACTIONS = [
    ("save",    {"filename": "slot0.bin"}),
    ("restore", {"filename": "slot0.bin"}),
    ("erase",   None),
]


@pytest.mark.parametrize("action,data", SLOT_ACTIONS)
def test_slot_action_disabled_without_admin_key(action: str, data: dict | None):
    global server
    server.slot_admin_key = None
    server.start()
    res = server.make_request("POST", f"/slots/0?action={action}", data=data)
    assert res.status_code == 501
    assert res.body["error"]["type"] == "not_supported_error"


@pytest.mark.parametrize("action,data", SLOT_ACTIONS)
@pytest.mark.parametrize("key", [None, "wrong-key"])
def test_slot_action_rejects_caller_without_admin_key(action: str, data: dict | None, key: str | None):
    global server
    server.start()
    res = server.make_request("POST", f"/slots/0?action={action}", data=data, headers={
        "Authorization": f"Bearer {key}" if key else None,
    })
    assert res.status_code == 401
    assert res.body["error"]["type"] == "authentication_error"


@pytest.mark.parametrize("action,data", SLOT_ACTIONS)
def test_slot_action_rejects_regular_api_key(action: str, data: dict | None):
    global server
    server.api_key = "regular-user-key"
    server.start()

    res = server.make_request("POST", "/completion", data={
        "prompt": "What is the capital of France?",
        "id_slot": 0,
        "cache_prompt": True,
    }, headers={"Authorization": "Bearer regular-user-key"})
    assert res.status_code == 200

    # a regular API user must not act on any slot
    res = server.make_request("POST", f"/slots/0?action={action}", data=data, headers={
        "Authorization": "Bearer regular-user-key",
    })
    assert res.status_code == 401
    assert res.body["error"]["type"] == "authentication_error"

    # the admin key is accepted for slot actions, but not for other endpoints
    res = server.make_request("POST", "/slots/0?action=save", data={"filename": "slot0.bin"}, headers=ADMIN_HEADERS)
    assert res.status_code == 200
    res = server.make_request("POST", "/completion", data={"prompt": "Hi"}, headers=ADMIN_HEADERS)
    assert res.status_code == 401


def test_slot_admin_key_scoped_to_slots_with_api_prefix():
    global server
    server.api_key = "regular-user-key"
    server.api_prefix = "/slotsx"
    server.start()

    # a prefix that starts with "/slots" must not turn the admin key into a general API key
    res = server.make_request("POST", "/slotsx/completion", data={"prompt": "Hi"}, headers=ADMIN_HEADERS)
    assert res.status_code == 401
    assert res.body["error"]["type"] == "authentication_error"

    res = server.make_request("POST", "/slotsx/slots/0?action=save", data={"filename": "slot0.bin"}, headers=ADMIN_HEADERS)
    assert res.status_code == 200


def test_slot_admin_key_rejected_for_static_files(tmp_path):
    global server
    (tmp_path / "slots").mkdir()
    (tmp_path / "slots" / "secret.txt").write_text("secret")
    server.api_key = "regular-user-key"
    server.public_path = str(tmp_path)
    server.start()

    # static files under a "slots" directory are not slot routes
    res = server.make_request("GET", "/slots/secret.txt", headers=ADMIN_HEADERS)
    assert res.status_code == 401


def test_slots_list_requires_admin_key_when_set():
    global server
    server.server_slots = True
    server.start()

    res = server.make_request("GET", "/slots")
    assert res.status_code == 401
    assert res.body["error"]["type"] == "authentication_error"

    res = server.make_request("GET", "/slots", headers=ADMIN_HEADERS)
    assert res.status_code == 200
    assert len(res.body) == server.n_slots

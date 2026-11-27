"""Encrypted stores from Python and the MCP server: run with bench/.venv/bin/python bench/tests/test_encryption.py"""
import os
import tempfile

import silt_memory
from silt_memory.mcp_server import Memory, key_from_env

SECRET = "zk3391p"


def embed(text):
    return [1.0, 0.5, 0.25, 0.125]


def refused(f, why):
    try:
        f()
    except RuntimeError as e:
        assert why in str(e), (why, e)
        return
    raise AssertionError(f"not refused: {why}")


def holding(root, needle):
    hits = []
    for d, _, files in os.walk(root):
        hits += [f for f in files if needle in open(os.path.join(d, f), "rb").read()]
    return hits


def main():
    path = tempfile.mkdtemp() + "/s"
    s = silt_memory.Store.create(path, "m", 4, passphrase="a private phrase")
    s.write(f"the door code is {SECRET}", embed(""))
    s.close()
    assert not holding(path, SECRET.encode()), "no file holds the plain text"
    refused(lambda: silt_memory.Store.open(path), "KeyNeeded")
    refused(lambda: silt_memory.Store.open(path, passphrase="wrong"), "WrongKey")
    refused(lambda: silt_memory.Store.open(path, passphrase="a", key=bytes(32)), "not both")
    s = silt_memory.Store.open(path, passphrase="a private phrase")
    assert SECRET in s.recall("door code", embed(""), k=1)[0][1]
    s.close()

    new = os.urandom(32)
    refused(lambda: silt_memory.Store.change_key(path, passphrase="a private phrase", new_key=b"short"), "32 bytes")
    silt_memory.Store.change_key(path, passphrase="a private phrase", new_key=new, new_key_id="keychain:test")
    refused(lambda: silt_memory.Store.open(path, passphrase="a private phrase"), "WrongKey")
    s = silt_memory.Store.join(path, key=new)
    assert SECRET in s.recall("door code", embed(""), k=1)[0][1]
    s.close()

    # a plain store, copied into an encrypted one
    plain = tempfile.mkdtemp() + "/plain"
    p = silt_memory.Store.create(plain, "m", 4)
    p.write(f"plain {SECRET}", embed(""))
    p.close()
    sealed = tempfile.mkdtemp() + "/sealed"
    r = silt_memory.Store.encrypt_into(plain, sealed, passphrase="copy phrase")
    assert r["memories"] == 1 and r["damaged_skipped"] == 0, r
    assert not holding(sealed, SECRET.encode()) and holding(plain, SECRET.encode())
    s = silt_memory.Store.open(sealed, passphrase="copy phrase")
    assert SECRET in s.recall("plain", embed(""), k=1)[0][1]
    s.close()

    # the MCP server: the key from the environment, a new store encrypted with it
    keyfile = tempfile.mkdtemp() + "/key"
    with open(keyfile, "w") as f:
        f.write(new.hex() + "\n")
    os.environ.pop("SILT_PASSPHRASE", None)
    os.environ["SILT_KEY_FILE"] = keyfile
    k = key_from_env()
    assert k["key"] == new and k["key_id"] == keyfile, k
    mcp_path = tempfile.mkdtemp() + "/m"
    memory = Memory(mcp_path, embed, embed, model="stand-in", key=k)
    memory.store.write(f"remember {SECRET}", embed(""))
    memory.close()
    assert not holding(mcp_path, SECRET.encode())
    refused(lambda: silt_memory.Store.open(mcp_path), "KeyNeeded")
    Memory(mcp_path, embed, embed, model="stand-in", key=k).close()  # reopens with it
    os.environ["SILT_PASSPHRASE"] = "both"
    try:
        key_from_env()
        raise AssertionError("both set")
    except ValueError:
        pass
    print("ok")


if __name__ == "__main__":
    main()

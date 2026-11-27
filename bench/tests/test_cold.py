"""The cold archive from Python: a folder, or an object with put, get and remove.
Run with bench/.venv/bin/python bench/tests/test_cold.py"""
import os
import tempfile
import silt_memory


class Shelf:
    """A cold archive in a dict, the way one in a database or bucket would look."""
    def __init__(self):
        self.items, self.gets = {}, 0

    def put(self, name, data):
        self.items["shelf:" + name] = bytes(data)
        return "shelf:" + name

    def get(self, location):
        self.gets += 1
        return self.items[location]

    def remove(self, location):
        self.items.pop(location, None)


def make(path):
    silt_memory.Store.create(path, "m", 4).close()
    silt_memory.Store.set_setting(path, "archive.file_mb", "0")  # a file per archiving sleep
    s = silt_memory.Store.open(path)
    a = s.write("the old code is vk52", [1.0, 0.0, 0.0, 0.0])
    b = s.write("an old place", [0.0, 1.0, 0.0, 0.0])
    s.flush()
    for mid, new, emb in [(a, "the code changed", [0.0, 0.0, 1.0, 0.0]), (b, "a new place", [0.0, 0.0, 0.0, 1.0])]:
        assert s.rewrite_on_surprise(mid, new, emb, lambda m, n: "contradicts") == "rewritten"
        s.sleep()
    return s, a


def main():
    # an object of one's own
    root = tempfile.mkdtemp() + "/s"
    s, a = make(root)
    shelf = Shelf()
    s.set_cold_archive(shelf)
    assert s.offload_archive() ["files"] == 1 and list(shelf.items) == ["shelf:a00000001.silt"]
    assert os.path.exists(root + "/archive/a00000001.cold")
    assert s.recall_detail(a)[0] == "the old code is vk52", "fetched through the object"
    s.close()
    os.remove(root + "/locator.silt")
    try:
        silt_memory.Store.open(root)
        raise AssertionError("a rebuild needs the cold archive")
    except RuntimeError as e:
        assert "Cold" in str(e) and "a00000001.silt" in str(e), e
    silt_memory.set_default_cold_archive(shelf)
    s = silt_memory.Store.open(root)
    silt_memory.set_default_cold_archive(None)
    s.delete(a)
    s.sleep()
    assert shelf.items == {}, "the purge removed the copy"
    assert silt_memory.files_holding(root, "vk52") == []
    s.close()

    # a folder
    root, far = tempfile.mkdtemp() + "/s", tempfile.mkdtemp() + "/far"
    s, a = make(root)
    s.set_cold_archive(far)
    assert s.offload_archive() == {"files": 1, "bytes": os.path.getsize(far + "/a00000001.silt")}
    assert s.recall_detail(a)[0] == "the old code is vk52"
    assert s.fetch_archive()["files"] == 1 and os.listdir(far) == []
    s.close()
    print("ok")


if __name__ == "__main__":
    main()

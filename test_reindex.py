import os, tempfile
import reindex
from reindex import check_gate, linked, point, promote, rollback, write_json

def failed(questions, ocr, chunks, active):
    return [name for name, ok, _ in check_gate(questions, ocr, chunks, active) if not ok]

base, ocr = {"close": 208, "weak": 1}, {"passed": 16}
assert failed(base, ocr, 1512, 1512) == []                                   # exactly at the baseline
assert failed({"close": 250, "weak": 0}, {"passed": 18}, 1600, 1512) == []   # better
assert failed({"close": 207, "weak": 1}, ocr, 1512, 1512) == ["close"]
assert failed({"close": 208, "weak": 2}, ocr, 1512, 1512) == ["weak"]
assert failed(base, {"passed": 15}, 1512, 1512) == ["ocr"]
assert failed(base, ocr, 125, 100) == [] and failed(base, ocr, 75, 100) == []
assert failed(base, ocr, 126, 100) == ["chunks"] and failed(base, ocr, 74, 100) == ["chunks"]
assert failed(None, None, 0, 1512) == ["close", "weak", "ocr", "chunks"]     # missing scores never pass
assert failed({}, {}, 1512, 0) == ["close", "weak", "ocr", "chunks"]

def raises(fn, *args):
    try:
        fn(*args)
    except (SystemExit, OSError):
        return True
    return False

with tempfile.TemporaryDirectory() as root:
    def build(name, passed=True):
        for f in ("index.faiss", "docs.pkl"):
            os.makedirs(os.path.join(root, name), exist_ok=True)
            with open(os.path.join(root, name, f), "w") as fh:
                fh.write(name)
        write_json(os.path.join(root, name, "metrics", "gate.json"), {"passed": passed})

    def served():
        return {open(os.path.join(root, "active", f)).read() for f in ("index.faiss", "docs.pkl")}

    build("v1"); build("v2"); build("bad", passed=False)
    point(root, "active", "v1")
    assert raises(rollback, root) and served() == {"v1"}          # nothing to go back to yet

    assert raises(promote, root, "bad") and served() == {"v1"}    # gate failed
    assert raises(promote, root, "nope") and served() == {"v1"}   # no such version

    real, os.replace = os.replace, lambda *a: (_ for _ in ()).throw(OSError("disk"))
    assert raises(promote, root, "v2") and served() == {"v1"}     # dies halfway: old index still served
    os.replace = real

    assert promote(root, "v2") == {"from": "v1", "to": "v2"}      # also clears the leftover temp link
    assert served() == {"v2"} and linked(root, "previous") == "v1"
    promote(root, "v2")
    assert linked(root, "previous") == "v1"                       # promoting twice keeps the rollback target

    rollback(root)
    assert served() == {"v1"} and linked(root, "previous") == "v2"

    reindex.ROOT = root
    os.environ["VERSION"] = "v1"
    assert raises(reindex.run_step, "chunk")                      # never rebuild over a version in use

with tempfile.TemporaryDirectory() as tmp:
    import ingest_free
    ingest_free.DATA_PATH, ingest_free.OCR_DIR = tmp, os.path.join(tmp, "ocr_review")
    reindex.ROOT = os.path.join(tmp, "versions")
    os.makedirs(os.path.join(reindex.ROOT, "v1")); os.makedirs(ingest_free.OCR_DIR)
    point(reindex.ROOT, "active", "v1")
    def put(name, text):
        with open(os.path.join(tmp, name), "w") as f:
            f.write(text)
    def detected():
        """Names of new, changed and removed files, or None when the rebuild is skipped."""
        try:
            r = reindex.detect(os.path.join(reindex.ROOT, "v2"))
        except SystemExit as e:
            assert e.code == reindex.SKIP
            return None
        return [[os.path.basename(p) for p in r[k]] for k in ("new", "changed", "removed")]

    put("a.pdf", "1"); put("b.pdf", "1"); put("notes.xyz", "1"); put("ocr_review/a.txt", "1")
    assert detected() == [["a.pdf", "b.pdf", "a.txt"], [], []]    # no manifest yet: everything is new
    write_json(os.path.join(reindex.ROOT, "v1", "manifest.json"), reindex.file_hashes())
    assert detected() is None                                     # nothing changed
    os.environ["FORCE"] = "True"
    assert detected() == [[], [], []]
    os.environ["FORCE"] = "False"
    put("c.pdf", "1"); put("ocr_review/a.txt", "2"); os.remove(os.path.join(tmp, "b.pdf"))
    assert detected() == [["c.pdf"], ["a.txt"], ["b.pdf"]]

print("ok")

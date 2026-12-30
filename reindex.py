"""
reindex.py: rebuild the search index in steps, test it, and promote it only if it is good enough.

The Airflow DAG in airflow/dags/ runs one step per task. Each step also works by hand:

    python reindex.py init                     # once: copy vectorstore/ in as the first version
    VERSION=try1 python reindex.py detect      # then ocr_text, chunk, embed, build_index,
                                               # retrieval_test, ocr_test, gate, promote
    python reindex.py report try1              # results and time per step
    python reindex.py rollback                 # back to the previous version

Settings come from the environment: VERSION, CHUNK_SIZE (default 900), FORCE (true/false).
"""

import hashlib
import json
import os
import re
import shutil
import sys
import time

ROOT = "index_versions"

# The gate. Scores of the committed index, measured with retrieval_tests.py. Change by hand only.
CLOSE_MIN    = 208
WEAK_MAX     = 1
OCR_MIN      = 16
CHUNK_CHANGE = 0.25   # chunk count may differ from the active version by at most this share

SKIP = 99             # Airflow marks the task skipped on this exit code


# ---------- versions ----------

def linked(root, name):
    """The version that the active/previous link points to, or None."""
    link = os.path.join(root, name)
    return os.readlink(link) if os.path.islink(link) else None

def point(root, name, version):
    """Point a link at a version. The rename is atomic, so readers see the old or the new one."""
    tmp = os.path.join(root, f".{name}.tmp")
    if os.path.lexists(tmp):
        os.remove(tmp)
    os.symlink(version, tmp)
    os.replace(tmp, os.path.join(root, name))

def promote(root, version):
    folder = os.path.join(root, version)
    for name in ("index.faiss", "docs.pkl"):
        if not os.path.exists(os.path.join(folder, name)):
            raise SystemExit(f"{version} has no {name}, not promoting")
    if not (read_step(folder, "gate") or {}).get("passed"):
        raise SystemExit(f"{version} has not passed the gate, not promoting")
    old = linked(root, "active")
    if old != version:
        if old:
            point(root, "previous", old)
        point(root, "active", version)
    return {"from": old, "to": version}

def rollback(root):
    current, previous = linked(root, "active"), linked(root, "previous")
    if not previous:
        raise SystemExit("no previous version to go back to")
    point(root, "active", previous)
    point(root, "previous", current)
    return {"from": current, "to": previous}


# ---------- step results ----------

def write_json(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1, ensure_ascii=False)

def read_json(path):
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)

def read_step(folder, step):
    return read_json(os.path.join(folder, "metrics", f"{step}.json"))


# ---------- gate ----------

def check_gate(questions, ocr, chunks, active_chunks):
    """Return [(condition, passed, detail)]. A missing score fails its condition."""
    close, weak = (questions or {}).get("close"), (questions or {}).get("weak")
    passed      = (ocr or {}).get("passed")
    change      = abs(chunks - active_chunks) / active_chunks if chunks and active_chunks else None
    return [
        ("close",  close  is not None and close  >= CLOSE_MIN,    f"{close}, needs {CLOSE_MIN} or more"),
        ("weak",   weak   is not None and weak   <= WEAK_MAX,     f"{weak}, needs {WEAK_MAX} or fewer"),
        ("ocr",    passed is not None and passed >= OCR_MIN,      f"{passed}, needs {OCR_MIN} or more"),
        ("chunks", change is not None and change <= CHUNK_CHANGE,
         f"{chunks} against {active_chunks} active, limit {CHUNK_CHANGE:.0%} either way"),
    ]


# ---------- steps ----------

def file_hashes():
    import ingest_free as ing
    paths = [os.path.join(ing.DATA_PATH, f) for f in ing.list_files()]
    if os.path.isdir(ing.OCR_DIR):
        paths += [os.path.join(ing.OCR_DIR, f) for f in sorted(os.listdir(ing.OCR_DIR)) if f.endswith(".txt")]
    hashes = {}
    for path in paths:
        with open(path, "rb") as f:
            hashes[path] = hashlib.sha256(f.read()).hexdigest()
    return hashes

def count_docs(folder):
    import pickle
    with open(os.path.join(folder, "docs.pkl"), "rb") as f:
        return len(pickle.load(f))

def detect(folder):
    active = linked(ROOT, "active")
    if not active:
        raise SystemExit("no active version yet, run: python reindex.py init")
    now = file_hashes()
    if not now:
        raise SystemExit("no course files found in data/")
    old = read_json(os.path.join(ROOT, active, "manifest.json")) or {}
    result = {
        "files":   len(now),
        "new":     sorted(set(now) - set(old)),
        "changed": sorted(p for p in now if p in old and now[p] != old[p]),
        "removed": sorted(set(old) - set(now)),
    }
    print({k: len(v) if isinstance(v, list) else v for k, v in result.items()})
    if not (result["new"] or result["changed"] or result["removed"]) and os.environ.get("FORCE", "").lower() != "true":
        print("nothing changed, skipping the rebuild")
        sys.exit(SKIP)
    write_json(os.path.join(folder, "manifest.json"), now)
    return result

def ocr_text(folder):
    """Extract every file, using the hand-checked text for scanned pages."""
    import ingest_free as ing
    from pypdf import PdfReader
    pages, skipped, no_text = {}, {}, {}
    files = ing.list_files()
    for name in files:
        path = os.path.join(ing.DATA_PATH, name)
        try:
            pages[name] = ing.extract_file(path)
        except Exception as e:
            skipped[name] = str(e)
            continue
        if name.lower().endswith(".pdf"):
            missing = set(range(1, len(PdfReader(path).pages) + 1)) - {n for n, _ in pages[name]}
            if missing:
                no_text[name] = sorted(missing)
    write_json(os.path.join(folder, "work", "pages.json"), pages)
    return {"files": len(files), "read": len(pages), "skipped": skipped, "pages_without_text": no_text}

def chunk(folder):
    import ingest_free as ing
    ing.CHUNK_SIZE = int(os.environ.get("CHUNK_SIZE") or ing.CHUNK_SIZE)
    docs = []
    for name, pages in read_json(os.path.join(folder, "work", "pages.json")).items():
        docs += ing.chunk_pages(name, pages)
    write_json(os.path.join(folder, "work", "docs.json"), docs)
    return {"chunk_size": ing.CHUNK_SIZE, "chunks": len(docs),
            "files_indexed": len({d["meta"]["source_file"] for d in docs})}

def embed(folder):
    import numpy as np
    import ingest_free as ing
    emb = ing.embed_docs(read_json(os.path.join(folder, "work", "docs.json")))
    np.save(os.path.join(folder, "work", "emb.npy"), emb)
    return {"vectors": emb.shape[0], "dim": emb.shape[1]}

def build_index(folder):
    import numpy as np
    import ingest_free as ing
    index_file, docs_file = os.path.join(folder, "index.faiss"), os.path.join(folder, "docs.pkl")
    docs = read_json(os.path.join(folder, "work", "docs.json"))
    ing.save_index(np.load(os.path.join(folder, "work", "emb.npy")), docs, index_file, docs_file)
    result = {"chunks": len(docs)}
    for path in (index_file, docs_file):
        with open(path, "rb") as f:
            result[os.path.basename(path)] = hashlib.sha256(f.read()).hexdigest()
    return result

def retrieval_test(folder):
    import retrieval_tests
    return retrieval_tests.question_test(folder)

def ocr_test(folder):
    import retrieval_tests
    return retrieval_tests.ocr_test(folder)

def gate(folder):
    active = linked(ROOT, "active")
    checks = check_gate(read_step(folder, "retrieval_test"), read_step(folder, "ocr_test"),
                        count_docs(folder), count_docs(os.path.join(ROOT, active)))
    for name, ok, detail in checks:
        print(f"{'PASS' if ok else 'FAIL'}  {name}: {detail}")
    return {"passed": all(ok for _, ok, _ in checks), "checks": checks}

def promote_step(folder):
    return promote(ROOT, os.path.basename(folder))

STEPS = {"detect": detect, "ocr_text": ocr_text, "chunk": chunk, "embed": embed, "build_index": build_index,
         "retrieval_test": retrieval_test, "ocr_test": ocr_test, "gate": gate, "promote": promote_step}


def run_step(step):
    # Airflow run ids contain ':' and '+', which don't belong in a folder name
    version = re.sub(r"[^A-Za-z0-9_-]+", "-", os.environ.get("VERSION", "")).strip("-")
    if not version or version in ("active", "previous"):
        raise SystemExit("set VERSION to a name for this build")
    if version in (linked(ROOT, "active"), linked(ROOT, "previous")):
        raise SystemExit(f"{version} is in use, start a new run instead of re-running this one")
    folder = os.path.join(ROOT, version)
    start  = time.time()
    result = STEPS[step](folder)
    result["seconds"] = round(time.time() - start, 2)
    write_json(os.path.join(folder, "metrics", f"{step}.json"), result)
    print({k: v for k, v in result.items() if k != "distances"})
    if step == "gate" and not result["passed"]:
        raise SystemExit("gate failed, the active index stays as it is")

def init():
    if linked(ROOT, "active"):
        raise SystemExit(f"already set up, active version is {linked(ROOT, 'active')}")
    folder = os.path.join(ROOT, "initial")
    os.makedirs(folder, exist_ok=True)
    for name in ("index.faiss", "docs.pkl"):
        shutil.copy2(os.path.join("vectorstore", name), folder)
    point(ROOT, "active", "initial")
    print("active version: initial (a copy of vectorstore/)")

def report(version):
    folder = os.path.join(ROOT, version)
    for step in STEPS:
        m = read_step(folder, step)
        if m is None:
            print(f"{step:15} did not run")
            continue
        shown = {k: len(v) if isinstance(v, (list, dict)) and k != "checks" else v
                 for k, v in m.items() if k not in ("seconds", "distances", "index.faiss", "docs.pkl")}
        print(f"{step:15} {m['seconds']:7.2f} s  {shown}")


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else ""
    if command in STEPS:
        run_step(command)
    elif command == "init":
        init()
    elif command == "rollback":
        print(rollback(ROOT))
        print("Pause the DAG until the course files are fixed, or the next run will rebuild the same index.")
    elif command == "report" and len(sys.argv) > 2:
        report(sys.argv[2])
    else:
        raise SystemExit(__doc__)

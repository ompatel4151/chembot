"""
retrieval_tests.py: score a search index without calling the chat model.

Usage:
    python retrieval_tests.py [index folder]     (default: vectorstore)

- Question test: distance from each question to its best chunk.
  close <= 0.9, possible <= 1.2, weak above that.
- OCR test: does the right scanned page reach the top 5?

These scores are for catching a drop between builds, not for tuning the search.
"""

import csv
import os
import pickle
import sys

import numpy as np

QUESTIONS_FILE = "logs/retrieval_check_250.csv"   # kept local; columns n and q are used
CLOSE, WEAK = 0.9, 1.2
TOP_K = 5

ELECTRONS = "Copy of electrons, configurations and orbitals.pdf"
IMF       = "IMF Text Reading.pdf"
ENTHALPY  = "enthalpy_inforgraphic (1).pdf"

# (start of the file name, page, question)
OCR_QUERIES = [
    (IMF, 1, "What is the geometry of sp3 hybrid orbitals?"),
    (IMF, 1, "Why is boiling point a good measure of the attraction between particles?"),
    (IMF, 2, "What is the boiling point of HF compared to HCl?"),
    (IMF, 2, "What are dipole-dipole forces?"),
    (IMF, 3, "Why is water polar but carbon dioxide nonpolar?"),
    (IMF, 4, "What is hydrogen bonding?"),
    (IMF, 5, "What are London dispersion forces?"),
    (ENTHALPY, 1, "What is the heat of formation of an element in its standard state?"),
    (ENTHALPY, 1, "Is delta H negative or positive for an exothermic reaction?"),
    (ENTHALPY, 1, "How do you calculate the enthalpy change of a reaction?"),
    ("Heat and Temperature Diagrams used for Group work, unit 6.pdf", 7,
     "How much heat is needed to turn 100 g of water at 50 C into steam at 120 C?"),
    ("Chem notes 3_21", 8, "What is the vapor pressure of water at 25 C?"),
    (ELECTRONS, 5, "How many electrons can the third energy level hold?"),
    (ELECTRONS, 6, "Which row of the periodic table has the 3d sublevel?"),
    (ELECTRONS, 7, "What does each part of the electron configuration 1s1 mean?"),
    (ELECTRONS, 8, "What is the electron configuration of iron?"),
    (ELECTRONS, 9, "In what order do electrons fill the sublevels?"),
    ("Unit 4, Compounds and Chemical Bonds.pptx.pdf", 2,
     "What happens to the charges when sodium gives an electron to chlorine?"),
]


def load(folder):
    import faiss
    from fastembed import TextEmbedding
    with open(os.path.join(folder, "docs.pkl"), "rb") as f:
        docs = pickle.load(f)
    index = faiss.read_index(os.path.join(folder, "index.faiss"))
    return docs, index, TextEmbedding(model_name="sentence-transformers/all-MiniLM-L6-v2")


def question_test(folder):
    docs, index, model = load(folder)
    with open(QUESTIONS_FILE, encoding="utf-8") as f:
        rows = [(int(r["n"]), r["q"]) for r in csv.DictReader(f)]
    vecs = np.array(list(model.embed([q for _, q in rows])), dtype=np.float32)
    best = index.search(vecs, 1)[0][:, 0]
    return {
        "questions": len(rows),
        "close":     int((best <= CLOSE).sum()),
        "possible":  int(((best > CLOSE) & (best <= WEAK)).sum()),
        "weak":      int((best > WEAK).sum()),
        "distances": {n: round(float(d), 4) for (n, _), d in zip(rows, best)},
    }


def ocr_test(folder):
    docs, index, model = load(folder)
    missed = []
    for name, page, question in OCR_QUERIES:
        vec = np.array(list(model.embed([question])), dtype=np.float32)
        found = [docs[i]["meta"] for i in index.search(vec, TOP_K)[1][0] if i >= 0]
        if not any(m["source_file"].startswith(name) and m["page_number"] == page for m in found):
            missed.append(question)
    return {"queries": len(OCR_QUERIES), "passed": len(OCR_QUERIES) - len(missed), "missed": missed}


if __name__ == "__main__":
    folder = sys.argv[1] if len(sys.argv) > 1 else "vectorstore"
    q = question_test(folder)
    q.pop("distances")
    print("questions:", q)
    print("ocr:", ocr_test(folder))

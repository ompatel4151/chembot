# Plan: automated re-indexing with Airflow

Status: built. Results are in the README under "Automated re-indexing". The plan below, including the pass/fail rules, is as it was written before any run. What changed afterwards is listed at the end.

Goal: when course files change, rebuild the search index, test it, and switch to it only if retrieval has not got worse. Everything runs locally in Docker, with no paid hosting.

## How it works today

1. Course files are put in `data/` by hand.
2. Scanned PDF pages are read separately, and the corrected text is saved in `data/ocr_review/<name>.txt` with `--- page N ---` markers.
3. `python ingest_free.py` extracts text, chunks it (900 characters, 200 overlap, breaking at sentence ends), embeds the chunks with all-MiniLM-L6-v2 through fastembed, and overwrites `vectorstore/index.faiss` and `vectorstore/docs.pkl`.
4. `python test_ingest.py` checks the extraction and chunking code.
5. The retrieval checks are run by hand and the numbers compared by eye.
6. `vectorstore/` is committed and pushed. Render redeploys on every push to `main`.

`app.py` reads the two files from `vectorstore/` once, when it starts. It never reloads them, so a new index needs a restart locally or a deploy on Render.

## What I found in the code

| Topic | Finding | What it means here |
|---|---|---|
| File count | 114 supported files, but only 111 end up in the index. Three old `.ppt` files can't be opened and are skipped. Two of them have `.pptx` copies that are indexed. | 1,512 chunks "from 114 files" is what the script prints. The DAG should report 114 found, 111 indexed, 3 skipped. |
| OCR | There is no OCR code in the repo. `ingest_free.py` reads text that was already checked by hand. | The OCR task will load that text and list scanned pages that have none. It will not run OCR. |
| Pages with no text | 6 pages in 4 PDFs have no extractable text and no checked text. | They are missing from the current index too. The task logs them and carries on. |
| Ingestion code | Extraction and chunking are functions. Embedding and the index build sit inside `main()`. | See decision 1. |
| 250-question test | It was run as a one-off command and never saved as a script. Rule: distance to the best match, close at 0.9 or less, weak above 1.2, possible in between. | I'll save it as a script with the same rule. Recorded result on the current index: 208 close, 41 possible, 1 weak. |
| 18-query OCR test | Also never saved in the repo. A query passes if the right page is in the top 5. | The recorded 17 of 18 is from the earlier 1,343-chunk index. There is no recorded score for the current 1,512 chunks. |
| Question file | The 250 questions are in `logs/`, which git ignores. | They stay local. The DAG reads them from there, so a fresh clone can't run the gate without that file. |

## Design

One DAG, `chembot_reindex`. Each task runs one step of a plain Python script, so every step can also be run and tested without Airflow.

```
detect -> ocr_text -> chunk -> embed -> build_index -> retrieval_test -> gate -> promote
                                                    -> ocr_test -------^
```

| Task | What it does | Logs |
|---|---|---|
| detect | Hashes files in `data/` and `data/ocr_review/` and compares them with the active version. Skips the rest if nothing changed, unless forced. | new, changed, removed |
| ocr_text | Runs the existing extraction, including the checked OCR text | files read, files skipped, pages with no text |
| chunk | Runs the existing `chunk_text` | chunk count |
| embed | Embeds with fastembed | vector count and size |
| build_index | Writes both index files into a new version folder | file hashes |
| retrieval_test | 250 questions | close, possible, weak |
| ocr_test | 18 queries | passed out of 18, and which failed |
| gate | Passes or fails the build | each condition and its result |
| promote | Switches the active version | old and new version |

Every task also records its run time. Results go to `metrics.json` in the version folder.

**Rebuilds are full, not partial.** The detect step decides whether to run, then all files are processed.

**Gate.** Promote only if close is at least 208 and weak is at most 1. If not, the gate task fails, promote never runs, and the DAG run is marked failed. The two numbers are fixed in one place and changed by hand.

**Versions and promotion.**

```
index_versions/            (ignored by git)
  <run id>/index.faiss, docs.pkl, manifest.json, metrics.json
  active   -> <run id>     (symlink)
  previous -> <run id>     (symlink)
```

Promotion makes a new symlink and renames it over `active`. The rename is atomic, and both index files change together because they share a folder. Rollback points `active` at `previous`. The first version is a copy of today's `vectorstore/`.

**App.** `app.py` gets one setting, `INDEX_DIR`, which defaults to `vectorstore`. A local app can run with `INDEX_DIR=index_versions/active`. Render keeps the default, so its behaviour does not change.

**The DAG never touches the live site.** To publish a promoted version, copy it into `vectorstore/`, commit and push by hand.

**Docker.** The official Airflow 3.4.1 compose file goes in `airflow/` unchanged, with a small override file for our image and folders.
- Compose loads `.env` from its own folder, so keeping it out of the repo root keeps the app's keys out of the containers. The repo root is not mounted.
- `data/`, the question file and `vectorstore/` are mounted read-only.
- The packages get their own Python 3.12 environment in the image, pinned to the versions that built the current index (faiss-cpu 1.13.0, fastembed 0.7.4, onnxruntime 1.19.2, numpy 2.0.2, pypdf 6.9.2, python-pptx 1.0.2, python-docx 1.2.0).

**Schedule.** Daily, with no catch-up, plus manual runs. It only fires while Docker is running.

## Pass/fail rules

| # | Rule | Passes if | Fails if |
|---|---|---|---|
| 1 | The DAG reproduces the current index | 114 files found, 111 indexed, 1,512 chunks, and every chunk's text and metadata match the committed `docs.pkl` in the same order | Any count or chunk differs |
| 2 | The DAG reproduces the current scores | 208 close, 41 possible, 1 weak, and the same OCR score that the committed index gets from the same script | Any number differs |
| 3 | A broken build is blocked | With chunk size 50, the gate fails, promote does not run, and `active` still points to the old version | The build is promoted |
| 4 | The old index is served until promotion | Hashes of `vectorstore/` are the same before and after every run, `active` changes only in the promote task, and a local app on `active` reports 1,512 chunks during and after the broken build | Any of these changes early |
| 5 | Nothing else breaks | One rollback restores the previous version, and `test_ingest.py`, `test_delatex.js` and the new gate and promotion tests all pass | Any of them fails |

A failed rule will be reported as failed. The rules and gate numbers will not be changed afterwards to make a run pass.

## Risks

- **Rule 3 could fail with the gate as designed.** The gate looks only at how near the best chunk is. Very short chunks can sit close to a short question while holding too little to answer it, so a chunk size of 50 might score well. Decision 2 covers this.
- **Vectors may differ slightly between macOS and Linux.** A question very near 0.9 or 1.2 could change group. Rule 2 would then fail, and I'd report which question moved.
- **The 250 questions are also used to evaluate answers.** The gate uses them only to catch a drop. They must not be used to tune chunking or search.
- **A good score doesn't prove good answers.** It shows that similar text was found, not that the answer is right.
- **Memory.** Airflow's compose file asks for at least 4 GB for Docker.

## Tests and measurements

- Unit tests for the gate: exactly at the baseline, one close match fewer, one weak match more, missing scores.
- Unit tests for promotion: the swap, a failure halfway through, and rollback.
- One full run on the current files, forced because nothing has changed.
- One run with chunk size 50.
- The README section "Automated re-indexing" will give total run time, time per task, chunk count, scores and whether the bad build was blocked, with the commands used. It will say these are single local runs.

## Decisions needed before building

1. **Splitting `main()`.** Embedding and the index build can't be called on their own today. I recommend moving those lines into small functions that `main()` then calls, with no change in logic. The other option is to copy them into the pipeline, which leaves two versions to keep in step.
2. **Extra gate conditions.** I recommend adding two now, before any run: the OCR score must not drop below the committed index's score, and the chunk count must stay within 25% of the active version. The report would show which condition blocked the bad build, so it stays clear whether the close and weak rule caught it alone. A large batch of new files could trip the 25% limit and need a manual override.

## Not included

- Automatic OCR of new scans
- Automatic publishing to Render
- Re-embedding only the changed files
- Alerts

## After approval

- Both decisions were approved before any run: `main()` was split into small functions, and the gate got the OCR and chunk count conditions.
- The committed index scored 16 of 18 on the OCR test, so 16 is the baseline. The 17 of 18 above was for the earlier 1,343-chunk index.
- Results are saved as one file per task in `metrics/` instead of a single `metrics.json`, because the two tests run at the same time.
- The first full run didn't need to be forced. The starting version has no file list, so every file counted as new.

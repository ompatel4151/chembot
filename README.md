# ChemBot - AI Chatbot for Chem 110

Built this as part of my summer research under Professor Abu Asaduzzaman at Penn State Harrisburg (MCREU Summer 2026). The idea was to create a chatbot that only answers from the actual course material — so it can't hallucinate or pull stuff from outside the syllabus.

**Live demo:** https://chembot-kvo3.onrender.com

## What it does

- Answers chemistry questions using the uploaded course slides and notes
- If a question isn't covered in the material, it says so instead of making something up
- Students log in with their name, section, and a class password
- Voice input (works on Chrome and Safari) and a read-aloud button on responses
- Remembers the last few messages so follow-up questions make sense
- Logs every question so the instructor can see what's being asked

## Instructor dashboard

There's a separate password-protected dashboard at `/teacher` that shows:

- Most-asked topics and where the class has knowledge gaps
- A per-student breakdown — what each student asked, topics they repeat, and questions the bot couldn't answer
- Recent activity across the whole class

The goal is to help the instructor spot what students struggle with most.

## Stack

- Flask (Python) backend
- Groq API — LLaMA 3.3 70B for answers, Whisper for voice transcription
- fastembed (ONNX) + FAISS for semantic search over the course content
- Postgres (Supabase) for storing questions
- Plain HTML/CSS/JS frontend, no framework
- Deployed on Render

## How the RAG part works

When you ask a question, it searches the embedded course material (PDFs, PowerPoints, Word docs) and pulls the most relevant chunks. Those chunks get passed to the LLM along with your question, and the model is told to only use that content to answer. This is the core of the research — testing whether this approach actually reduces hallucinations compared to just asking an LLM directly.

## Running it locally

```bash
git clone https://github.com/ompatel4151/chembot.git
cd chembot
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and fill in your values. Then add your course files to the `data/` folder and run:

```bash
python ingest_free.py   # builds the search index from data/
python app.py
```

Without a `DATABASE_URL` it just logs questions to a local file, so you don't need a database to try it out locally.

## Automated re-indexing

An Airflow DAG rebuilds the search index when course files change, tests it, and switches to it only if retrieval has not got worse. It runs locally in Docker and never touches the live site. The design and the pass/fail rules are in [PLAN_AIRFLOW.md](PLAN_AIRFLOW.md).

```
detect -> ocr_text -> chunk -> embed -> build_index -> retrieval_test + ocr_test -> gate -> promote
```

There is no automatic OCR. `ocr_text` loads text that was typed up and checked by hand, and lists scanned pages that have none.

**The gate.** A build is promoted only if all four hold. Otherwise the run fails and the current index stays.

| Condition | Needs |
|---|---|
| Close matches (best distance 0.9 or less) | at least 208 of 250 |
| Weak matches (best distance above 1.2) | at most 1 |
| OCR test (right page in the top 5) | at least 16 of 18 |
| Chunk count | within 25% of the active version |

### Running it

Needs Docker with at least 4 GB of memory, the course files in `data/`, and the 250 test questions in `logs/retrieval_check_250.csv`. The course files and questions are not in this repo.

```bash
python reindex.py init                      # once: vectorstore/ becomes the first version
cp airflow/env.example airflow/.env
cd airflow
docker compose build
docker compose up -d                        # http://localhost:8080, login airflow / airflow
docker compose exec airflow-scheduler airflow dags unpause chembot_reindex
```

After that it checks for changed files once a day while Docker is running. To start a run by hand:

```bash
docker compose exec airflow-scheduler airflow dags trigger chembot_reindex --conf '{"force": true}'
```

From the repo root:

```bash
python reindex.py report <version>          # results and time per step
python reindex.py rollback                  # back to the previous version (pause the DAG first)
INDEX_DIR=index_versions/active python app.py
```

To publish a promoted index, copy `index.faiss` and `docs.pkl` from `index_versions/active/` into `vectorstore/`, then commit and push.

### Results

One local run of each kind on 30 December 2026: Apple silicon Mac, 10 cores and 8 GB for Docker, with other containers running. Times are from Airflow and are single measurements, not averages.

| | Current files | Broken build (chunk size 50) |
|---|---|---|
| Files found / indexed | 114 / 111 | 114 / 106 |
| Chunks | 1,512 | 12,763 |
| Close / possible / weak | 208 / 41 / 1 | 244 / 6 / 0 |
| OCR test | 16 of 18 | 7 of 18 |
| Gate | passed, promoted | **blocked** (OCR test and chunk count) |
| Total run time | 69.7 s | 58.5 s |

| Task | Current files | Broken build |
|---|---|---|
| detect | 2.0 s | 0.5 s |
| ocr_text | 24.4 s | 25.4 s |
| chunk | 0.2 s | 0.3 s |
| embed | 34.0 s | 24.1 s |
| build_index | 0.4 s | 0.2 s |
| retrieval_test | 2.6 s | 2.3 s |
| ocr_test | 1.1 s | 1.1 s |
| gate | 0.1 s | 0.1 s |
| promote | 0.1 s | did not run |

The broken build scored **better** than the real index on close and weak matches, because tiny chunks sit close to short questions while holding little to answer them. Those two conditions alone would have promoted it. The OCR test and the chunk count are what stopped it.

| Rule | Result |
|---|---|
| 1. Reproduces the current index | Passed: same 1,512 chunks, metadata and order |
| 2. Reproduces the current scores | Passed: 208 / 41 / 1, and 16 of 18 on both |
| 3. Broken build is blocked | Passed, but only because of the two added conditions |
| 4. Old index served until promotion | Passed: `vectorstore/` never changed, and an app started during the broken build loaded the 1,512-chunk index |
| 5. Nothing else breaks | Passed: rollback works and all tests pass |

These scores show that similar text was found, not that the chatbot's answers are right.

Tests:

```bash
python test_ingest.py && python test_reindex.py && node test_delatex.js
python retrieval_tests.py vectorstore       # scores for any index folder
```

## Environment variables

| Variable | Purpose |
|---|---|
| `GROQ_API_KEY` | Groq API key (required) |
| `SECRET_KEY` | Any random string, used for Flask sessions |
| `TEACHER_PASSWORD` | Password for the instructor dashboard |
| `STUDENT_PASSWORD` | Class password students use to log in |
| `DATABASE_URL` | Postgres connection string (optional — falls back to a local file if unset) |
| `INDEX_DIR` | Folder to load the search index from (optional, defaults to `vectorstore`) |

## Research background

This is part of my MCREU research project at Penn State Harrisburg. The research looks at using RAG (Retrieval-Augmented Generation) to make educational AI more accurate and less likely to give students wrong information. Professor Asaduzzaman is my faculty mentor.

---

Om Patel | Penn State Harrisburg

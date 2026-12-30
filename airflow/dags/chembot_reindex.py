"""Rebuild ChemBot's search index when course files change, and promote it only if the gate passes."""

from datetime import datetime

from airflow.providers.standard.operators.bash import BashOperator
from airflow.sdk import DAG, Param

with DAG(
    dag_id="chembot_reindex",
    schedule="@daily",
    start_date=datetime(2026, 1, 1),
    catchup=False,
    max_active_runs=1,
    params={
        "chunk_size": Param(900, type="integer", minimum=1),
        "force": Param(False, type="boolean", description="Rebuild even if no file changed"),
    },
) as dag:

    def step(name):
        return BashOperator(
            task_id=name,
            bash_command=f"/opt/chembot-venv/bin/python -u reindex.py {name}",
            cwd="/opt/chembot",
            env={
                "VERSION": "{{ run_id }}",
                "CHUNK_SIZE": "{{ params.chunk_size }}",
                "FORCE": "{{ params.force }}",
            },
            append_env=True,
        )

    build = step("build_index")
    step("detect") >> step("ocr_text") >> step("chunk") >> step("embed") >> build
    build >> [step("retrieval_test"), step("ocr_test")] >> step("gate") >> step("promote")

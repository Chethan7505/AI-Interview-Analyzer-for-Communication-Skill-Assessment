"""
job_queue.py — Async Pipeline Job Manager
==========================================
Manages background processing of interview answers.

Architecture:
  - ONE daemon worker thread (sequential) — avoids RAM/GPU contention on i5+4GB
  - queue.Queue for job scheduling
  - Thread-safe job state via threading.Lock
  - Streamlit polls job status; no callbacks needed

Why sequential (not parallel)?
  Whisper small needs ~1.5GB RAM per run. Running two simultaneously
  on 16GB with the rest of the system active risks OOM on Windows.
  Sequential processing with async UI (Q2 records while Q1 processes)
  gives good UX without hardware risk.

Usage:
  from src.utils.job_queue import get_queue, Job, JobStatus

  queue = get_queue()
  job   = Job(job_id="sess_abc_Q1", video_path="...", ...)
  queue.submit(job)

  # Poll from Streamlit:
  status = queue.get_status("sess_abc_Q1")
  result = queue.get_result("sess_abc_Q1")   # None until DONE
"""

import queue
import threading
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Optional

from src.utils.logger import get_logger


# ============================================================================
# JOB MODEL
# ============================================================================

class JobStatus(Enum):
    QUEUED     = "queued"
    PROCESSING = "processing"
    DONE       = "done"
    ERROR      = "error"


@dataclass
class Job:
    video_path:         str
    session_output_dir: str
    question_id:        str
    job_id:             str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    status:             JobStatus = JobStatus.QUEUED
    result:             Optional[dict] = None
    error:              Optional[str] = None
    queued_at:          float = field(default_factory=time.time)
    started_at:         Optional[float] = None
    finished_at:        Optional[float] = None

    @property
    def elapsed_seconds(self) -> Optional[float]:
        if self.started_at is None:
            return None
        end = self.finished_at or time.time()
        return round(end - self.started_at, 1)

    @property
    def wait_seconds(self) -> float:
        return round(time.time() - self.queued_at, 1)


# ============================================================================
# JOB QUEUE (Singleton)
# ============================================================================

class PipelineJobQueue:
    """
    Singleton background job queue.
    One instance per process — shared across all Streamlit reruns.

    Thread safety: all job state reads/writes go through self._lock.
    """

    _instance:     Optional["PipelineJobQueue"] = None
    _instance_lock: threading.Lock = threading.Lock()

    def __new__(cls) -> "PipelineJobQueue":
        with cls._instance_lock:
            if cls._instance is None:
                inst = super().__new__(cls)
                inst._initialized = False
                cls._instance = inst
        return cls._instance

    def __init__(self):
        if self._initialized:
            return
        self._queue:  queue.Queue = queue.Queue()
        self._jobs:   dict        = {}
        self._lock:   threading.Lock = threading.Lock()
        self._logger              = get_logger("job_queue")

        # Single daemon worker — dies when main process exits
        self._worker = threading.Thread(
            target=self._worker_loop, daemon=True, name="pipeline-worker"
        )
        self._worker.start()
        self._initialized = True
        self._logger.info("PipelineJobQueue initialised — worker thread started.")

    # ─────────────────────────────────────────────────────────────────────────
    # PUBLIC API
    # ─────────────────────────────────────────────────────────────────────────

    def submit(self, job: Job) -> str:
        """Add a job to the queue. Returns job_id."""
        with self._lock:
            self._jobs[job.job_id] = job
        self._queue.put(job)
        self._logger.info(
            f"Job submitted: {job.job_id} | Q={job.question_id} | "
            f"queue_size={self._queue.qsize()}"
        )
        return job.job_id

    def get_status(self, job_id: str) -> Optional[JobStatus]:
        with self._lock:
            j = self._jobs.get(job_id)
            return j.status if j else None

    def get_result(self, job_id: str) -> Optional[dict]:
        """Returns result dict if DONE, None otherwise."""
        with self._lock:
            j = self._jobs.get(job_id)
            return j.result if j and j.status == JobStatus.DONE else None

    def get_job(self, job_id: str) -> Optional[Job]:
        with self._lock:
            return self._jobs.get(job_id)

    def get_error(self, job_id: str) -> Optional[str]:
        with self._lock:
            j = self._jobs.get(job_id)
            return j.error if j else None

    def all_finished(self, job_ids: list) -> bool:
        """True if all given job_ids are DONE or ERROR."""
        terminal = {JobStatus.DONE, JobStatus.ERROR}
        with self._lock:
            return all(
                self._jobs.get(jid) and self._jobs[jid].status in terminal
                for jid in job_ids
            )

    def count_done(self, job_ids: list) -> int:
        with self._lock:
            return sum(
                1 for jid in job_ids
                if self._jobs.get(jid) and self._jobs[jid].status == JobStatus.DONE
            )

    def queue_size(self) -> int:
        return self._queue.qsize()

    def summary(self, job_ids: list) -> dict:
        """Returns status summary for a list of job_ids."""
        with self._lock:
            out = {}
            for jid in job_ids:
                j = self._jobs.get(jid)
                if j:
                    out[jid] = {
                        "status":    j.status.value,
                        "question":  j.question_id,
                        "elapsed_s": j.elapsed_seconds,
                        "score":     j.result["final_score"] if j.result else None,
                        "error":     j.error,
                    }
            return out

    # ─────────────────────────────────────────────────────────────────────────
    # INTERNAL WORKER
    # ─────────────────────────────────────────────────────────────────────────

    def _worker_loop(self):
        """Runs in daemon thread. Processes jobs one at a time."""
        self._logger.info("Worker loop started.")
        while True:
            job: Job = self._queue.get()
            try:
                self._process(job)
            except Exception as e:
                # Should not reach here — _process handles its own exceptions
                with self._lock:
                    job.status     = JobStatus.ERROR
                    job.error      = str(e)
                    job.finished_at = time.time()
                self._logger.error(f"Unhandled error in job {job.job_id}: {e}")
            finally:
                self._queue.task_done()

    def _process(self, job: Job):
        """Execute all four pipeline phases for one answer."""
        with self._lock:
            job.status     = JobStatus.PROCESSING
            job.started_at = time.time()

        self._logger.info(
            f"Processing job {job.job_id} | Q={job.question_id} | "
            f"waited {job.wait_seconds}s in queue"
        )

        try:
            from src.pipeline_runner import run_full_pipeline
            result = run_full_pipeline(
                video_path=job.video_path,
                question_id=job.question_id,
                session_output_dir=job.session_output_dir,
            )
            with self._lock:
                job.status      = JobStatus.DONE
                job.result      = result
                job.finished_at = time.time()

            self._logger.info(
                f"Job {job.job_id} DONE | "
                f"score={result['final_score']}/100 | "
                f"elapsed={job.elapsed_seconds}s"
            )

        except Exception as e:
            with self._lock:
                job.status      = JobStatus.ERROR
                job.error       = str(e)
                job.finished_at = time.time()
            self._logger.error(f"Job {job.job_id} ERROR: {e}")


# ============================================================================
# SINGLETON ACCESSOR
# ============================================================================

_queue_instance: Optional[PipelineJobQueue] = None

def get_queue() -> PipelineJobQueue:
    """
    Get the singleton PipelineJobQueue.
    Call this from Streamlit — safe across reruns.
    """
    global _queue_instance
    if _queue_instance is None:
        _queue_instance = PipelineJobQueue()
    return _queue_instance
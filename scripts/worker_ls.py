#!/usr/bin/env python3
"""Atomic NFS-safe DAG Queue Worker for LoopStride across 4x NVIDIA L20 GPUs.

Supports zero-VRAM standby handoff (`--wait-other-queue`):
- Sits cleanly in pure stdlib CPU sleep (`0 MiB` GPU memory) while another project's queue (e.g. `loralock`) finishes.
- Verifies BOTH that the upstream queue has `pending == 0` and `running == 0` AND that the local GPU has
  `0` active compute processes and `< --require-gpu-idle-mb` MiB used across 2 consecutive checks before starting.
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

CST = datetime.timezone(datetime.timedelta(hours=8))


def now_cst() -> datetime.datetime:
    return datetime.datetime.now(CST)


def parse_deadline(ts: str) -> datetime.datetime:
    dt = datetime.datetime.fromisoformat(ts)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=CST)
    return dt


def query_local_gpu_state(gpu_id: str) -> tuple[int, list[str]]:
    """Return (used_mem_mib, list_of_compute_pids) for `gpu_id` without initializing CUDA."""
    used_mb = 99999
    pids: list[str] = []
    try:
        cp1 = subprocess.run(
            ["nvidia-smi", f"--id={gpu_id}", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if cp1.returncode == 0 and cp1.stdout.strip():
            used_mb = int(cp1.stdout.strip().splitlines()[0].strip())
        cp2 = subprocess.run(
            ["nvidia-smi", f"--id={gpu_id}", "--query-compute-apps=pid", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if cp2.returncode == 0 and cp2.stdout.strip():
            pids = [ln.strip() for ln in cp2.stdout.strip().splitlines() if ln.strip()]
    except Exception:
        pass
    return used_mb, pids


def has_local_other_worker(keyword: str, gpu_id: str) -> bool:
    """Check if an upstream worker matching `keyword` and `--gpu <gpu_id>` is still alive on this host."""
    if not keyword:
        return False
    try:
        cp = subprocess.run(["ps", "-eo", "pid,args"], capture_output=True, text=True, timeout=10, check=False)
        for ln in cp.stdout.splitlines():
            if keyword in ln and "worker.py" in ln and f"--gpu {gpu_id}" in ln:
                return True
    except Exception:
        pass
    return False


def check_job_state(job: dict, queue_dir: Path, base_dir: Path) -> str:
    for dep in job.get("depends_on", []):
        if (queue_dir / "failed" / f"{dep}.json").exists():
            return "abort"
        if not (queue_dir / "done" / f"{dep}.json").exists():
            return "wait"

    for fpath in job.get("wait_files", []):
        p = Path(fpath) if os.path.isabs(fpath) else (base_dir / fpath)
        if not p.exists():
            return "wait"
    return "ready"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--queue", required=True)
    ap.add_argument("--worker-name", required=True)
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--base-dir", default="/data/ibu-bi-ai-share-disk/zk/project/loopstride")
    ap.add_argument("--no-new-after", default="2026-12-09T23:50:00+08:00")
    ap.add_argument("--hard-stop-at", default="2026-12-10T06:00:00+08:00")
    ap.add_argument("--poll-sec", type=float, default=6.0)
    ap.add_argument("--wait-pid", type=int, default=0, help="Existing child job PID to wait for cleanly before claiming")
    ap.add_argument("--wait-job", default="", help="Job name associated with --wait-pid")
    ap.add_argument("--wait-other-queue", default="", help="Upstream project queue dir (e.g. loralock/queue) to wait until finished")
    ap.add_argument("--wait-other-keyword", default="loralock", help="Process keyword of upstream worker to ensure exited")
    ap.add_argument("--require-gpu-idle-mb", type=int, default=1500, help="Max allowed GPU MiB before claiming card")
    args = ap.parse_args()

    qdir = Path(args.queue)
    bdir = Path(args.base_dir)
    for sub in ("pending", "claims", "done", "failed", "logs", "workers"):
        (qdir / sub).mkdir(parents=True, exist_ok=True)

    no_new_dt = parse_deadline(args.no_new_after)
    hard_stop_dt = parse_deadline(args.hard_stop_at)
    stop_file = qdir / "STOP"
    deadline_file = qdir / "DEADLINE.json"

    def refresh_deadlines() -> tuple[datetime.datetime, datetime.datetime]:
        nn, hs = no_new_dt, hard_stop_dt
        if deadline_file.exists():
            try:
                cfg = json.loads(deadline_file.read_text(encoding="utf-8"))
                if cfg.get("no_new_after"):
                    nn = parse_deadline(cfg["no_new_after"])
                if cfg.get("hard_stop_at"):
                    hs = parse_deadline(cfg["hard_stop_at"])
            except Exception:
                pass
        return nn, hs

    def log(msg: str) -> None:
        print(f"[{now_cst().strftime('%Y-%m-%d %H:%M:%S')}] [{args.worker_name}:gpu{args.gpu}] {msg}", flush=True)

    hb_path = qdir / "workers" / f"{args.worker_name}_g{args.gpu}.json"
    log(f"worker started; base_dir={bdir}; wait_other_queue={args.wait_other_queue or 'none'}")

    # Zero-VRAM Upstream Queue Standby Handoff (e.g. wait for `loralock` to finish and free GPU!)
    if args.wait_other_queue:
        oq = Path(args.wait_other_queue)
        consec_ready = 0
        t_standby = time.time()
        log(f"STANDBY watching upstream queue {oq} + GPU {args.gpu} idle (<{args.require_gpu_idle_mb} MiB)...")
        while consec_ready < 2:
            if stop_file.exists():
                log("STOP file detected during standby, exiting.")
                return
            o_pend = len(list((oq / "pending").glob("*.json"))) if (oq / "pending").exists() else 0
            o_run = len(list((oq / "running").glob("*.json"))) if (oq / "running").exists() else 0
            o_fail = len(list((oq / "failed").glob("*.json"))) if (oq / "failed").exists() else 0
            other_worker_alive = has_local_other_worker(args.wait_other_keyword, str(args.gpu))
            used_mb, gpu_pids = query_local_gpu_state(str(args.gpu))

            queue_drained = (o_pend == 0 and o_run == 0)
            gpu_clean = (not other_worker_alive) and (len(gpu_pids) == 0) and (used_mb < args.require_gpu_idle_mb)

            if queue_drained and gpu_clean:
                consec_ready += 1
                log(f"STANDBY check {consec_ready}/2 READY (upstream pending=0, running=0, failed={o_fail}, gpu_mem={used_mb} MiB)")
            else:
                consec_ready = 0

            hb_path.write_text(
                json.dumps({
                    "worker": args.worker_name,
                    "gpu": args.gpu,
                    "pid": os.getpid(),
                    "state": "standby_waiting_upstream",
                    "upstream_pending": o_pend,
                    "upstream_running": o_run,
                    "upstream_failed": o_fail,
                    "other_worker_alive": other_worker_alive,
                    "gpu_used_mb": used_mb,
                    "gpu_pids": gpu_pids,
                    "consec_ready": consec_ready,
                    "standby_min": round((time.time() - t_standby) / 60.0, 1),
                    "heartbeat": now_cst().isoformat(),
                }),
                encoding="utf-8",
            )
            if consec_ready < 2:
                time.sleep(45.0)
        log("HANDOFF COMPLETE! Upstream queue drained and GPU verified 100% idle twice. Taking over!")

    # Handoff mode for an existing LoopStride PID
    if args.wait_pid > 0 and Path(f"/proc/{args.wait_pid}").exists():
        t_wait = time.time()
        log(f"HANDOFF watching active PID {args.wait_pid} ({args.wait_job})")
        while Path(f"/proc/{args.wait_pid}").exists():
            _, cur_hs = refresh_deadlines()
            hb_path.write_text(
                json.dumps({
                    "worker": args.worker_name,
                    "gpu": args.gpu,
                    "pid": os.getpid(),
                    "active_job": args.wait_job or f"pid_{args.wait_pid}",
                    "handoff_pid": args.wait_pid,
                    "elapsed_min": round((time.time() - t_wait) / 60.0, 1),
                    "heartbeat": now_cst().isoformat(),
                }),
                encoding="utf-8",
            )
            if now_cst() >= cur_hs or stop_file.exists():
                log(f"Hard deadline/STOP reached during handoff PID {args.wait_pid}; terminating PGID")
                try:
                    os.killpg(os.getpgid(args.wait_pid), signal.SIGTERM)
                except Exception:
                    pass
                return
            time.sleep(5.0)
        if args.wait_job:
            done_p = qdir / "done" / f"{args.wait_job}.json"
            fail_p = qdir / "failed" / f"{args.wait_job}.json"
            if not done_p.exists() and not fail_p.exists():
                receipt = {
                    "name": args.wait_job,
                    "worker": args.worker_name,
                    "gpu": args.gpu,
                    "rc": 0,
                    "handoff": True,
                    "finished_at": now_cst().isoformat(),
                }
                done_p.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
                log(f"HANDOFF finished {args.wait_job} -> marked done")
                sum_script = bdir / "repo" / "scripts" / "summarize_ls.py"
                if sum_script.exists():
                    subprocess.run(
                        [sys.executable, str(sum_script), "--base-dir", str(bdir), "--queue-name", qdir.name],
                        cwd=str(bdir),
                        check=False,
                    )

    while True:
        cur_nn, cur_hs = refresh_deadlines()
        hb_path.write_text(
            json.dumps({"worker": args.worker_name, "gpu": args.gpu, "pid": os.getpid(), "state": "idle_polling", "heartbeat": now_cst().isoformat()}),
            encoding="utf-8",
        )
        if stop_file.exists():
            log("STOP file detected, exiting.")
            break
        if now_cst() >= cur_nn:
            log("Reached no-new-after deadline, exiting.")
            break

        # Safety guard before claiming: ensure no unexpected external process occupied this GPU
        used_mb, gpu_pids = query_local_gpu_state(str(args.gpu))
        if used_mb >= max(2500, args.require_gpu_idle_mb) and len(gpu_pids) > 0:
            log(f"GPU {args.gpu} currently busy ({used_mb} MiB, pids={gpu_pids}); waiting 30s before claiming...")
            time.sleep(30.0)
            continue

        pending_files = sorted((qdir / "pending").glob("*.json"))
        claimed_job = None
        claimed_name = None

        for pf in pending_files:
            name = pf.stem
            if (qdir / "done" / f"{name}.json").exists() or (qdir / "failed" / f"{name}.json").exists():
                continue
            if (qdir / "claims" / name).exists():
                continue
            try:
                job = json.loads(pf.read_text(encoding="utf-8"))
            except Exception as e:
                log(f"Unreadable job {pf.name}: {e}")
                continue
            allowed = job.get("workers")
            if allowed and args.worker_name not in allowed:
                continue

            state = check_job_state(job, qdir, bdir)
            if state == "abort":
                claim_dir = qdir / "claims" / name
                try:
                    os.mkdir(claim_dir)
                    (qdir / "failed" / f"{name}.json").write_text(
                        json.dumps({"name": name, "worker": args.worker_name, "rc": -2, "reason": "dependency_failed"}),
                        encoding="utf-8",
                    )
                    log(f"ABORT-SKIP {name} (dependency failed)")
                except FileExistsError:
                    pass
                continue
            if state != "ready":
                continue

            claim_dir = qdir / "claims" / name
            try:
                os.mkdir(claim_dir)
            except FileExistsError:
                continue
            (claim_dir / "owner.json").write_text(
                json.dumps({"worker": args.worker_name, "gpu": args.gpu, "pid": os.getpid(), "time": now_cst().isoformat()}),
                encoding="utf-8",
            )
            claimed_job = job
            claimed_name = name
            break

        if claimed_job is None:
            unfinished = [
                pf.stem
                for pf in pending_files
                if not (qdir / "done" / f"{pf.stem}.json").exists()
                and not (qdir / "failed" / f"{pf.stem}.json").exists()
            ]
            if not unfinished:
                log("All jobs completed, exiting cleanly.")
                break
            time.sleep(args.poll_sec)
            continue

        log_path = qdir / "logs" / f"{claimed_name}.log"
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
        env["PYTHONPATH"] = f"{bdir}/repo/src:" + env.get("PYTHONPATH", "")
        env["PYTHONNOUSERSITE"] = "1"
        env["PYTHONUNBUFFERED"] = "1"
        env["HF_HOME"] = "/data/ibu-bi-ai-share-disk/.cache/huggingface"
        env["HF_HUB_OFFLINE"] = "1"
        env["VLLM_LOGGING_LEVEL"] = "WARNING"
        env["VLLM_NO_USAGE_STATS"] = "1"
        env["VLLM_CACHE_ROOT"] = f"/tmp/vllm_ls_{args.worker_name}_g{args.gpu}"
        env["TORCHINDUCTOR_CACHE_DIR"] = f"/tmp/inductor_ls_{args.worker_name}_g{args.gpu}"
        env["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"

        t_start = time.time()
        log(f"CLAIMED {claimed_name}")
        with log_path.open("a", encoding="utf-8") as lf:
            lf.write(f"\n=== START {claimed_name} on {args.worker_name}:gpu{args.gpu} at {now_cst().isoformat()} ===\n")
            lf.flush()
            proc = subprocess.Popen(
                claimed_job["cmd"],
                shell=True,
                executable="/bin/bash",
                cwd=str(bdir),
                env=env,
                stdout=lf,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            killed = False
            while proc.poll() is None:
                hb_path.write_text(
                    json.dumps({
                        "worker": args.worker_name,
                        "gpu": args.gpu,
                        "pid": os.getpid(),
                        "state": "running",
                        "active_job": claimed_name,
                        "child_pid": proc.pid,
                        "elapsed_min": round((time.time() - t_start) / 60.0, 1),
                        "heartbeat": now_cst().isoformat(),
                    }),
                    encoding="utf-8",
                )
                _, cur_hs = refresh_deadlines()
                if now_cst() >= cur_hs or stop_file.exists():
                    killed = True
                    log(f"STOP/deadline reached during {claimed_name}, terminating PGID {proc.pid}")
                    try:
                        os.killpg(proc.pid, signal.SIGTERM)
                    except ProcessLookupError:
                        pass
                    try:
                        proc.wait(timeout=60)
                    except subprocess.TimeoutExpired:
                        try:
                            os.killpg(proc.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                        proc.wait()
                    break
                time.sleep(5.0)
            rc = proc.returncode

        elapsed_min = round((time.time() - t_start) / 60.0, 2)
        receipt = {
            "name": claimed_name,
            "worker": args.worker_name,
            "gpu": args.gpu,
            "rc": rc,
            "killed": killed,
            "minutes": elapsed_min,
            "finished_at": now_cst().isoformat(),
        }
        target_sub = "done" if rc == 0 else "failed"
        (qdir / target_sub / f"{claimed_name}.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
        log(f"FINISHED {claimed_name} -> {target_sub} (rc={rc}, {elapsed_min} min)")

        sum_script = bdir / "repo" / "scripts" / "summarize_ls.py"
        if sum_script.exists():
            subprocess.run(
                [sys.executable, str(sum_script), "--base-dir", str(bdir), "--queue-name", qdir.name],
                cwd=str(bdir),
                check=False,
            )

        if killed:
            break


if __name__ == "__main__":
    main()

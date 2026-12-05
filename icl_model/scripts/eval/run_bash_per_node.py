#!/usr/bin/env python3
"""Use torchrun to execute one Bash script per node, in node-rank order.

Run the same command and ordered script list on every node. For example:
    torchrun --nnodes=2 --nproc-per-node=1 --node-rank=0 \
        --master-addr=<master-ip> --master-port=29502 \
        scripts/eval/run_bash_per_node.py first.sh second.sh

Use --node-rank=1 on the second node. Multiple local workers are supported,
but only LOCAL_RANK=0 executes Bash. Relative paths use the launch directory.
All workers wait until every script has finished; any failed script makes
all workers exit with a nonzero status. The timeout applies to distributed
communication, not to the total runtime of the Bash scripts.
"""

from __future__ import annotations

import argparse
import os
import shutil
import signal
import subprocess
import sys
import time
from datetime import timedelta
from pathlib import Path

import torch.distributed as dist


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scripts", nargs="+", help="One Bash script per node, in node-rank order")
    parser.add_argument("--timeout-seconds", type=int, default=180, help="Distributed communication timeout (default: 180)")
    parser.add_argument("--local-rank", "--local_rank", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.timeout_seconds <= 0:
        parser.error("--timeout-seconds must be positive")
    required = ("RANK", "WORLD_SIZE", "LOCAL_RANK", "GROUP_RANK")
    missing = [name for name in required if name not in os.environ]
    if missing:
        parser.error(f"Launch with torchrun; missing environment variables: {', '.join(missing)}")

    local_rank = int(os.environ["LOCAL_RANK"])
    node_rank = int(os.environ["GROUP_RANK"])
    bash = shutil.which("bash")
    process = None

    def interrupted(signum, frame):
        raise SystemExit(128 + signum)

    previous_handlers = {
        sig: signal.signal(sig, interrupted) for sig in (signal.SIGTERM, signal.SIGINT)
    }
    try:
        dist.init_process_group(
            backend="gloo", init_method="env://", timeout=timedelta(seconds=args.timeout_seconds)
        )
        records = [None] * dist.get_world_size()
        dist.all_gather_object(records, {
            "node_rank": node_rank,
            "local_rank": local_rank,
            "scripts": args.scripts,
        })
        node_ranks = sorted({record["node_rank"] for record in records})
        leaders = [record["node_rank"] for record in records if record["local_rank"] == 0]
        error = None
        if any(record["scripts"] != args.scripts for record in records):
            error = "All nodes must receive the same ordered script list."
        elif sorted(leaders) != node_ranks:
            error = "Expected exactly one LOCAL_RANK=0 worker per node."
        elif len(node_ranks) != len(args.scripts):
            error = f"Node count ({len(node_ranks)}) does not match script count ({len(args.scripts)})."
        else:
            script = Path(args.scripts[node_ranks.index(node_rank)]).expanduser().resolve()
            local_error = None
            if local_rank == 0:
                if bash is None:
                    local_error = f"Node {node_rank}: bash is not available."
                elif not script.is_file() or not os.access(script, os.R_OK):
                    local_error = f"Node {node_rank}: script is not a readable file: {script}"
            errors = [None] * dist.get_world_size()
            dist.all_gather_object(errors, local_error)
            error = "\n".join(message for message in errors if message) or None
        if error:
            if local_rank == 0:
                print(f"[dispatch][ERROR] {error}", file=sys.stderr, flush=True)
            return 1

        launch_error = None
        if local_rank == 0:
            print(f"[dispatch] node_rank={node_rank} nodes={len(node_ranks)} script={script}", flush=True)
            child_env = os.environ.copy()
            # Nested Accelerate/torchrun launches need their own worker identity.
            worker_variables = {
                "RANK", "WORLD_SIZE", "LOCAL_RANK", "LOCAL_WORLD_SIZE",
                "GROUP_RANK", "GROUP_WORLD_SIZE", "ROLE_RANK", "ROLE_WORLD_SIZE",
                "ROLE_NAME", "MASTER_ADDR", "MASTER_PORT",
            }
            for name in list(child_env):
                if name in worker_variables or name.startswith("TORCHELASTIC_"):
                    del child_env[name]
            try:
                process = subprocess.Popen(
                    [bash, str(script)], env=child_env, start_new_session=True
                )
            except OSError as exc:
                launch_error = str(exc)
                print(f"[dispatch][ERROR] node_rank={node_rank}: {exc}", file=sys.stderr, flush=True)

        reported = False
        while True:
            status = None
            if local_rank == 0:
                returncode = 127 if launch_error is not None else process.poll()
                status = {"node_rank": node_rank, "returncode": returncode}
                if returncode is not None and not reported:
                    print(
                        f"[dispatch] node_rank={node_rank} script exited with code {returncode}; "
                        "waiting for all nodes.", flush=True,
                    )
                    reported = True
            statuses = [None] * dist.get_world_size()
            # Exchange short status updates instead of blocking in a barrier for
            # the whole evaluation, which could exceed the communication timeout.
            dist.all_gather_object(statuses, status)
            node_statuses = [item for item in statuses if item is not None]
            if all(item["returncode"] is not None for item in node_statuses):
                failures = [item for item in node_statuses if item["returncode"] != 0]
                if dist.get_rank() == 0:
                    if failures:
                        print(f"[dispatch][ERROR] All scripts finished; failures: {failures}", file=sys.stderr, flush=True)
                    else:
                        print("[dispatch] All scripts finished successfully.", flush=True)
                return 1 if failures else 0
            time.sleep(1)
    finally:
        # An interrupted worker or broken process group must not leave Bash
        # and its child processes running without their dispatcher.
        if process is not None and process.poll() is None:
            try:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
            except ProcessLookupError:
                pass
        if dist.is_initialized():
            dist.destroy_process_group()
        for sig, handler in previous_handlers.items():
            signal.signal(sig, handler)


if __name__ == "__main__":
    sys.exit(main())

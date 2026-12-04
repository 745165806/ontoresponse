"""Launch at most two independent extraction shards when GPUs are available."""

import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time

from data import DEADLINE, HERE, ROOT, blocks, folder


def idle():
    def query(kind, fields):
        result = subprocess.check_output(
            ["nvidia-smi", f"--query-{kind}={fields}", "--format=csv,noheader,nounits"],
            text=True,
        )
        return [line.split(", ") for line in result.splitlines() if line.strip()]

    busy = set()
    for uuid, pid, used in query("compute-apps", "gpu_uuid,pid,used_memory"):
        # The workstation has always-resident UI servers. Admit their GPU only
        # when utilization is low and the service holds its small idle allocation.
        try:
            ui = b"ComfyUI/main.py" in Path(f"/proc/{pid}/cmdline").read_bytes()
        except OSError:
            ui = False
        if not ui or int(used) > 350:
            busy.add(uuid)
    return {
        int(i)
        for i, u, n, free, util in query(
            "gpu", "index,uuid,name,memory.free,utilization.gpu"
        )
        if "RTX A6000" in n and u not in busy and int(free) > 42000 and int(util) < 15
    }


def main():
    running = {}
    stable = set()
    retries = 0
    with (HERE / "logs/workers.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            while time.time() < DEADLINE - 900:
                for gpu, (p, log) in list(running.items()):
                    if p.poll() is not None:
                        print("exit", gpu, p.returncode, flush=True)
                        log.close()
                        del running[gpu]
                        if p.returncode:
                            retries += 1
                            if retries >= 3:
                                raise RuntimeError(
                                    "GPU workers repeatedly failed, see logs"
                                )
                pending = [
                    name
                    for name in ("fit", "dev", "fmfcc", "df")
                    if len(list(folder("parts", name).glob("*.npz")))
                    < len(blocks(name))
                ]
                if not pending and not running:
                    print("all GPU blocks complete", flush=True)
                    return
                free = idle()
                for gpu in sorted(stable & free - set(running)):
                    if len(running) >= 2 or not pending:
                        break
                    log = (HERE / "logs" / f"gpu{gpu}.log").open("a", buffering=1)
                    env = dict(
                        os.environ,
                        CUDA_VISIBLE_DEVICES=str(gpu),
                        CUDA_DEVICE_ORDER="PCI_BUS_ID",
                        OPENBLAS_NUM_THREADS="1",
                        OMP_NUM_THREADS="1",
                        MKL_NUM_THREADS="1",
                        NUMBA_CACHE_DIR="/tmp/onto-mos-numba",
                        MPLCONFIGDIR="/tmp/onto-mos-mpl",
                        PYTHONPATH=str(ROOT),
                    )
                    cmd = [
                        sys.executable,
                        "-u",
                        str(HERE / "extract.py"),
                        "--device",
                        "cuda:0",
                    ]
                    p = subprocess.Popen(
                        cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT
                    )
                    running[gpu] = (p, log)
                    print("start", gpu, p.pid, cmd, flush=True)
                stable = free
                time.sleep(15)
        finally:
            for p, log in running.values():
                if p.poll() is None:
                    p.terminate()
                p.wait()
                log.close()
    raise TimeoutError("24h limit")


if __name__ == "__main__":
    main()

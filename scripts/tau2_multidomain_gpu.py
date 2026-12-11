"""GPU services and child lifecycle for the τ² studies. Reuses the verified retail deployment guard."""

from __future__ import annotations

from contextlib import ExitStack, closing, contextmanager
import csv
import fcntl
from http.client import HTTPConnection, HTTPException
import json
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import threading
import time
import xml.etree.ElementTree as ET

HW_MODELS = ("user", "agent")
HW_GPUS = (2, 3)
HW_LOCK_DIR = Path("/tmp") / f"sase-retail-gpu-locks-{os.getuid()}"
# 与已有 SaSe 部署共用同一设备锁和四卡总锁。 / Cooperate with the existing two- and four-card launchers.
FOUR_PLAN = Path(
    "/data/xieshichao/runs/SaSe/20261203-tau2-retail-sase-ablation/preregistration.json"
)


def _hw_compute_pids(processes):
    """区分空计算列表与不可读的遥测。 / Distinguish no compute clients from unknown telemetry."""
    if processes is None or (processes.text or "").strip() not in ("", "None"):
        return None
    compute_pids = set()
    for entry in processes:
        pid = entry.findtext("pid", "").strip()
        kind = entry.findtext("type", "").strip()
        if entry.tag != "process_info" or not pid.isdecimal() or int(pid) <= 0:
            return None
        if kind == "G":
            continue
        if "C" not in kind.split("+"):
            return None
        compute_pids.add(int(pid))
    return compute_pids


def _hw_cards(index_csv, xml):
    indices = {}
    for i, physical in csv.reader(index_csv.splitlines()):
        uuid, index = physical.strip(), int(i)
        if uuid in indices or index in indices.values() or index < 0:
            raise RuntimeError("GPU index/UUID mapping is ambiguous")
        indices[uuid] = index
    cards = {}
    for node in ET.fromstring(xml).findall("gpu"):
        uuid = node.findtext("uuid", "")
        if node.findtext("product_name") != "NVIDIA GeForce RTX 3090":
            continue
        if (
            not re.fullmatch(
                r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}", uuid
            )
            or uuid not in indices
        ):
            raise RuntimeError("Unmapped RTX 3090 UUID")
        compute_pids = _hw_compute_pids(node.find("processes"))
        # 保留同一次采样中的名称，短命进程退出后也可诊断。 / Keep names from this sample, even if a PID exits.
        pid_names = {
            p.findtext("pid", "").strip(): Path(p.findtext("process_name", "")).name
            or "unknown"
            for p in node.findall("processes/process_info")
            if p.findtext("type", "").strip() != "G"
        }

        def measure(path, unit):
            s = node.findtext(path, "").split()
            return (
                int(s[0]) if len(s) == 2 and s[0].isdigit() and s[1] == unit else None
            )

        idx = indices[uuid]
        if idx in cards:
            raise RuntimeError("Ambiguous GPU index")
        cards[idx] = dict(
            index=idx,
            uuid=uuid,
            compute_pids=compute_pids,
            pid_names=pid_names,
            used=measure("fb_memory_usage/used", "MiB"),
            free=measure("fb_memory_usage/free", "MiB"),
            util=measure("utilization/gpu_util", "%"),
        )
    return cards


def _hw_probe():
    def query(args):
        return subprocess.check_output(
            ["nvidia-smi", "-i", "2,3", *args], text=True, timeout=10
        )

    return _hw_cards(
        query(["--query-gpu=index,uuid", "--format=csv,noheader"]), query(["-q", "-x"])
    )


def _hw_idle(d):
    return (
        d["compute_pids"] == set()
        and d["util"] is not None
        and 0 <= d["util"] <= 5
        and d["used"] is not None
        and 0 <= d["used"] <= 256
    )


def _hw_require_idle(cards, fresh):
    for card in cards:
        live = fresh.get(card["index"])
        if not live or live["uuid"] != card["uuid"] or not _hw_idle(live):
            raise RuntimeError(f"GPU {card['index']} is no longer verifiably idle")


def _hw_require_owner(card, pid, current):
    live = current.get(card["index"])
    other_gpus = [
        other["index"]
        for other in current.values()
        if other["uuid"] != card["uuid"] and pid in (other["compute_pids"] or ())
    ]
    if (
        not live
        or live["uuid"] != card["uuid"]
        or live["compute_pids"] != {pid}
        or live["used"] is None
        or live["used"] <= 0
        or live["util"] is None
        or not 0 <= live["util"] <= 100
        or other_gpus
    ):
        sample = live or {}
        pids = sample.get("compute_pids")
        raise RuntimeError(
            f"Cannot verify exclusive compute process {pid} on GPU {card['index']}: "
            f"compute_pids={sorted(pids) if pids is not None else None}, "
            f"pid_names={sample.get('pid_names', {})!r}, used={sample.get('used')} MiB, "
            f"util={sample.get('util')}%, uuid={sample.get('uuid')}, owner_on_other_gpus={other_gpus}"
        )
    return live


def _hw_watch(finished, check_children, check_owner, abort):
    """单次遥测失败留痕，连续三次才退出。 / Log each failed sample and stop after three in a row."""
    failures = 0
    while not finished.wait(1):
        try:
            check_children()
        except Exception as error:
            abort(error)
            return
        try:
            check_owner()
        except (
            RuntimeError,
            OSError,
            subprocess.SubprocessError,
            ET.ParseError,
            ValueError,
        ) as error:
            failures += 1
            print(
                f"{time.strftime('%Y-%m-%dT%H:%M:%S%z')} ownership sample {failures}/3: {error}",
                file=sys.stderr,
                flush=True,
            )
            if failures == 3:
                abort(error)
                return
        except Exception as error:
            abort(error)
            return
        else:
            failures = 0


def _hw_lock(stack, file, mode):
    fcntl.flock(file, mode | fcntl.LOCK_NB)
    stack.callback(fcntl.flock, file, fcntl.LOCK_UN)


def _hw_reserve(stack):
    # 与四卡启动器共享总锁，设备锁仅覆盖分配的两张卡。 / Lock only our assigned devices under the shared plan lock.
    if FOUR_PLAN.is_file():
        _hw_lock(stack, stack.enter_context(FOUR_PLAN.open("rb")), fcntl.LOCK_SH)
    cards = _hw_probe()
    if any(i not in cards or not _hw_idle(cards[i]) for i in HW_GPUS):
        raise RuntimeError(f"Assigned GPUs {HW_GPUS} must both be idle RTX 3090s")
    directory = HW_LOCK_DIR
    directory.mkdir(mode=0o700, exist_ok=True)
    st = directory.lstat()
    if (
        not directory.is_dir()
        or directory.is_symlink()
        or st.st_uid != os.getuid()
        or st.st_mode & 0o077
    ):
        raise RuntimeError("GPU lock directory is not private")
    keys = [key for i in HW_GPUS for key in (f"index-{i}", cards[i]["uuid"])]
    for key in sorted(keys):
        _hw_lock(stack, stack.enter_context((directory / key).open("a")), fcntl.LOCK_EX)
    fresh = _hw_probe()
    _hw_require_idle([cards[i] for i in HW_GPUS], fresh)
    return {model: fresh[i] for model, i in zip(HW_MODELS, HW_GPUS)}


def full_layers(text):
    """核对分子及分母，允许切换网络深度。 / Require all layers on exactly one visible CUDA device."""
    matches = re.findall(r"\boffloaded (\d+)/(\d+) layers to GPU\b", text)
    if re.search(r"\bfound 1 CUDA devices?\b", text) and matches:
        n, total = matches[-1]
        if int(n) > 0 and n == total and all(pair == (n, total) for pair in matches):
            return int(total)
    return None


def server_args(plan, role, port):
    model = plan[role]
    return [
        plan["server"],
        "-m",
        model["weight"],
        "--alias",
        model["alias"],
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--no-webui",
        "--cors-origins",
        "localhost",
        "--jinja",
        "--reasoning",
        "off",
        "--chat-template-kwargs",
        '{"enable_thinking":false}',
        "--temp",
        str(plan["temperature"]),
        "--seed",
        str(plan["seed"]),
        "--parallel",
        "1",
        "--ctx-size",
        str(plan["ctx_size"]),
        "--predict",
        str(plan["max_tokens"]),
        "--threads",
        "4",
        "--threads-batch",
        "4",
        "--batch-size",
        "128",
        "--ubatch-size",
        "64",
        "--flash-attn",
        "on",
        "--cache-type-k",
        "q8_0",
        "--cache-type-v",
        "q8_0",
        "--cache-ram",
        "0",
        "--fit",
        "off",
        "--log-verbosity",
        "4",
        "--split-mode",
        "none",
        "--n-gpu-layers",
        "all",
    ]


def _hw_stop(proc):
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=25)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def _hw_json(port, path):
    with closing(HTTPConnection("127.0.0.1", port, timeout=3)) as conn:
        conn.request("GET", path)
        response = conn.getresponse()
        if response.status != 200:
            raise OSError(f"{path} yielded HTTP {response.status}")
        return json.load(response)


def _hw_process(proc_dir, args, uuid, port):
    argv = (proc_dir / "cmdline").read_bytes().decode().rstrip("\0").split("\0")
    environ = (proc_dir / "environ").read_bytes().split(b"\0")
    address = f"0100007F:{port:04X}"
    table = (proc_dir / "net/tcp").read_text().splitlines()[1:]
    listeners = {
        f"socket:[{row[9]}]"
        for line in table
        if len(row := line.split()) >= 10 and row[1] == address and row[3] == "0A"
    }
    if (
        argv != args
        or not (proc_dir / "exe").samefile(args[0])
        or b"CUDA_VISIBLE_DEVICES=" + uuid.encode() not in environ
    ):
        raise RuntimeError("Provider command, engine or CUDA visibility does not match")
    for fd in (proc_dir / "fd").iterdir():
        try:
            if os.readlink(fd) in listeners:
                return argv
        except FileNotFoundError:
            continue  # Ephemeral connection closed between listing and reading.
    raise RuntimeError("Provider does not own its advertised loopback listener")


@contextmanager
def providers(plan, service_dir):
    """Yield model-name → ready Path; the caller owns its scheduler and the unique directory."""
    service_dir = Path(service_dir)
    with ExitStack() as owned:
        cards = _hw_reserve(owned)
        _hw_require_idle(cards.values(), _hw_probe())

        # 延迟启动期间的信号至子进程登记后处理。 / Own child handles before acting on cancellation.
        entered, interrupted, monitor_error = False, [], []

        def cancel(signum, frame):
            if entered:
                raise RuntimeError(
                    monitor_error[0]
                    if monitor_error
                    else f"Service session interrupted (signal {signum})"
                )
            interrupted.append(signum)

        for signum in (signal.SIGTERM, signal.SIGINT, signal.SIGUSR1):
            prior = signal.signal(signum, cancel)
            owned.callback(signal.signal, signum, prior)
        sockets = {k: owned.enter_context(socket.socket()) for k in HW_MODELS}
        for sock in sockets.values():
            sock.bind(("127.0.0.1", 0))
        children, paths, ports, launch_times = {}, {}, {}, {}
        for name in HW_MODELS:
            if interrupted:
                raise RuntimeError("Service startup cancelled")
            spec, card, folder = plan[name], cards[name], service_dir / name
            folder.mkdir(mode=0o700)
            port = ports[name] = sockets[name].getsockname()[1]
            sockets[name].close()
            args = server_args(plan, name, port)
            env = dict(
                os.environ,
                CUDA_VISIBLE_DEVICES=card["uuid"],
                CUDA_DEVICE_ORDER="PCI_BUS_ID",
                LD_LIBRARY_PATH="/usr/local/cuda-12.8/lib64:"
                + str(Path(args[0]).parent),
            )
            log = owned.enter_context((folder / "provider.log").open("xb"))
            _hw_require_idle([card], _hw_probe())
            launch_times[name] = time.monotonic()
            proc = subprocess.Popen(
                args, env=env, stdout=log, stderr=log, start_new_session=True
            )
            children[name] = proc
            owned.callback(_hw_stop, proc)

        def check_children():
            if interrupted or any(
                proc.poll() is not None for proc in children.values()
            ):
                raise RuntimeError(
                    f"Model service exited or launch cancelled; logs in {service_dir}"
                )

        deadline = time.monotonic() + 600
        while len(paths) < 2 and time.monotonic() < deadline:
            check_children()
            boot = _hw_probe()
            for name, child in children.items():
                card = cards[name]
                seen = boot.get(card["index"])
                if (
                    not seen
                    or seen["uuid"] != card["uuid"]
                    or seen["compute_pids"] is None
                    or not seen["compute_pids"] <= {child.pid}
                    or seen["used"] is None
                    or seen["util"] is None
                ):
                    raise RuntimeError(
                        f"GPU {card['index']} changed ownership or telemetry during startup"
                    )
            for name, proc in children.items():
                if name in paths:
                    continue
                port, spec, card = ports[name], plan[name], cards[name]
                try:
                    props = _hw_json(port, "/props")
                    models = _hw_json(port, "/v1/models")
                except (OSError, ValueError, HTTPException):
                    continue
                if (
                    props.get("total_slots") != 1
                    or props.get("default_generation_settings", {}).get("n_ctx")
                    != plan["ctx_size"]
                    or spec["alias"]
                    not in [m.get("id") for m in models.get("data", [])]
                ):
                    raise RuntimeError(
                        f"Wrong live model, slot count or context for {name}"
                    )
                folder = service_dir / name
                layers = full_layers(
                    (folder / "provider.log").read_text(errors="replace")
                )
                if layers is None:
                    raise RuntimeError(
                        f"{name} did not report complete single-device layer offload"
                    )
                argv = _hw_process(
                    Path("/proc") / str(proc.pid), proc.args, card["uuid"], port
                )
                selected = _hw_require_owner(card, proc.pid, _hw_probe())
                paths[name] = folder / "ready.json"
                draft = folder / "ready.tmp"
                draft.write_text(
                    json.dumps(
                        dict(
                            pid=proc.pid,
                            args=argv,
                            endpoint=f"http://127.0.0.1:{port}/v1",
                            gpu=[[card["index"], card["uuid"]]],
                            model=spec["alias"],
                            model_sha256=spec["sha256"],
                            binary_sha256=plan["server_sha256"],
                            offloaded_layers=layers,
                            total_layers=layers,
                            context_per_slot=plan["ctx_size"],
                            slots=1,
                            free_before_mib=card["free"],
                            used_at_ready_mib=selected["used"],
                            ready_seconds=time.monotonic() - launch_times[name],
                        ),
                        indent=2,
                    )
                    + "\n"
                )
                draft.replace(paths[name])
            if len(paths) < 2:
                time.sleep(1)
        if len(paths) != 2:
            raise TimeoutError("Timed out waiting for both exclusively owned providers")

        def check_owner():
            live = _hw_probe()
            for name, child in children.items():
                _hw_require_owner(cards[name], child.pid, live)

        check_children()
        check_owner()
        finished = threading.Event()

        def abort(error):
            monitor_error.append(str(error))
            if not finished.is_set():
                os.kill(os.getpid(), signal.SIGUSR1)

        watcher = threading.Thread(
            target=_hw_watch,
            args=(finished, check_children, check_owner, abort),
            daemon=True,
        )
        watcher.start()
        try:
            entered = True
            check_children()
            yield paths
            check_children()
            check_owner()
        finally:
            entered = False
            finished.set()
            watcher.join()


def _two_wait_trial(command, log, lock_fd):
    """Keep the driver PID reserved until its isolated Hermes process group is cleaned up."""
    from contextlib import contextmanager
    import os
    import signal
    import subprocess
    import time

    @contextmanager
    def defer_cancellation():
        pending, previous = [], {}
        try:
            for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGUSR1):
                previous[sig] = signal.signal(
                    sig, lambda number, frame: pending.append(number)
                )
            yield pending
        finally:
            for sig, handler in previous.items():
                signal.signal(sig, handler)

    def signal_group(sig):
        try:
            os.killpg(child.pid, sig)
        except ProcessLookupError:
            return False
        return True

    child = None
    driver_exited = False
    try:
        # A cancellation in Popen must not leave a new group whose PID was never recorded.
        with defer_cancellation() as at_launch:
            child = subprocess.Popen(
                command,
                stdout=log,
                stderr=subprocess.STDOUT,
                pass_fds=(lock_fd,),
                start_new_session=True,
                env=dict(
                    os.environ,
                    CUDA_VISIBLE_DEVICES="",
                    PYTHONDONTWRITEBYTECODE="1",
                    TOKENIZERS_PARALLELISM="false",
                    LITELLM_LOCAL_MODEL_COST_MAP="True",
                    HF_HUB_OFFLINE="1",
                    TRANSFORMERS_OFFLINE="1",
                ),
            )
        if at_launch:
            raise InterruptedError(
                f"trial cancelled during launch (signal {at_launch[0]})"
            )
        # WNOWAIT retains the group leader's PID even when Hermes outlives the driver.
        os.waitid(os.P_PID, child.pid, os.WEXITED | os.WNOWAIT)
        driver_exited = True
    finally:
        if child is not None:
            with defer_cancellation() as at_cleanup:
                try:
                    if not driver_exited and signal_group(signal.SIGTERM):
                        time.sleep(2)
                finally:
                    signal_group(signal.SIGKILL)
                    code = child.wait()
            if at_cleanup:
                raise InterruptedError(
                    f"trial cancelled during cleanup (signal {at_cleanup[0]})"
                )
    return code

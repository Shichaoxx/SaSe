"""Read registered airline audit inputs after moving a trusted run. / 迁移后校验冻结输入。"""

from contextlib import contextmanager
from hashlib import sha256
from importlib import import_module
from pathlib import Path
import sys


def task_file(plan, tau_root=None):
    """The callers verify the original task digest, including for relocated checkouts."""
    root = Path(tau_root if tau_root is not None else plan["tau_root"])
    return root / "data/tau2/domains/airline/tasks.json"


def registered_tasks(plan):
    tasks = plan["tasks"]
    if not tasks or any(
        not isinstance(t, str) or not t.isascii() or not t.isdecimal() for t in tasks
    ):
        raise ValueError("expected a nonempty list of numbered task IDs")
    if len(set(tasks)) != len(tasks):
        raise ValueError("duplicate registered task IDs")
    return tasks


@contextmanager
def frozen_methods(root, plan):
    """Load this run's verified methods in isolation from the current checkout's module cache."""
    sources = (root / "sources").resolve()
    names = ("tau2_policy", "tau2_multidomain_policy", "tau2_system_prompt")
    for rel, digest in plan["sources"].items():
        path = (sources / rel).resolve()
        if (
            not path.is_relative_to(sources)
            or sha256(path.read_bytes()).hexdigest() != digest
        ):
            raise ValueError(f"changed frozen source {rel}")
    dependencies = {
        "sase/__init__.py",
        "sase/core.py",
        *(f"scripts/{n}.py" for n in names),
    }
    if dependencies.difference(plan["sources"]):
        raise ValueError("missing frozen analysis dependencies")

    # 两批可能使用同名不同版本的模块。 / Save and restore the interpreter's import state.
    old_path = sys.path[:]
    managed = set(names) | {"sase", "sase.core"}
    previous = {name: sys.modules.pop(name) for name in managed if name in sys.modules}
    old_bytecode = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        sys.path[:0] = [str(sources / "scripts"), str(sources)]
        core = import_module("sase.core")
        if Path(core.__file__).resolve() != sources / "sase/core.py":
            raise ValueError("import escaped frozen run: sase.core")
        modules = [import_module(name) for name in names]
        for mod, name in zip(modules, names):
            if Path(mod.__file__).resolve() != sources / "scripts" / f"{name}.py":
                raise ValueError(f"import escaped frozen run: {name}")
        yield modules[1], modules[2].system_prompt_hashes
    finally:
        sys.path[:] = old_path
        for name in managed:
            sys.modules.pop(name, None)
        sys.modules.update(previous)
        sys.dont_write_bytecode = old_bytecode

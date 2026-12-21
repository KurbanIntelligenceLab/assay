"""
assay_sandbox.py -- run an agent's program without letting it touch anything
that matters.

The programs executed here are written by a language model and are not
reviewed by anyone before they run. They install packages, read the benchmark's
data and write files. They run in a container with the benchmark mounted
read-only and one writable working directory, never on the host directly.

Two backends, same interface, because the code has to run in both places:
  docker     -- a laptop, for exercising the pipeline
  apptainer  -- the cluster, where the real logging pass runs (HPC nodes have
                no docker daemon and no root)

The workspace mirrors the benchmark repository's layout, because the task
instructions and the evaluation scripts both use paths relative to it.

WHAT THE SOLVER IS ALLOWED TO SEE IS NARROWER THAN WHAT THE EVALUATOR SEES.
The benchmark directory holds `gold_programs/` and `eval_programs/gold_results/`
alongside the datasets. Mounting all of it into the solver container would let
generated code read the reference answers -- read-only stops modification, not
inspection -- and the entire paper rests on the solver and the verifiers never
having access to them. So:

    solver run     <ws>/benchmark/datasets/   ONLY, read-only
    evaluator run  <ws>/benchmark/            whole tree, read-only

    <ws>/program_to_eval/  (the program under test)
    <ws>/pred_results/     (whatever it writes)
"""
from __future__ import annotations

import os
import shutil
import subprocess
import time

INSTALL_AND_RUN = r"""
set -o pipefail
mkdir -p /ws/pred_results
if [ -n "$ASSAY_PIP_INSTALL" ]; then
  # Call pipreqs as a MODULE, not as a command. With `pip install --target` the
  # console script lands in <site>/bin, which is not on PATH inside the container,
  # so the bare command works on a laptop image and fails on the cluster.
  python -m pipreqs.pipreqs /ws/program_to_eval \
      --savepath=/ws/instance_requirements.txt --mode no-pin >/dev/null 2>&1 \
    || { echo "ASSAY_PIPREQS_FAILED" >&2; exit 90; }
  # Install ONLY what is missing. The base site already carries the benchmark's
  # package set; reinstalling pandas and numpy into a per-attempt directory cost
  # ~50 s an attempt, which is 50+ hours across a full logging pass.
  python - <<'ASSAY_FILTER'
import importlib.metadata as md, pathlib, re
have = set()
for d in md.distributions():
    n = (d.metadata["Name"] or "").lower().replace("_", "-")
    if n:
        have.add(n)
# pipreqs reads import statements and cannot tell a PyPI package from a local
# one. Several tasks ship helper modules inside their own data folder and import
# them ("from benchmark.datasets.X.scripts.Y import ..."), so `benchmark` is a
# directory here, not something to install -- and a name like that resolves on
# PyPI to an unrelated project whose build fails.
local = set()
for entry in pathlib.Path("/ws").iterdir():
    if entry.is_dir() or entry.suffix == ".py":
        nm = entry.name[:-3] if entry.suffix == ".py" else entry.name
        local.add(nm.lower().replace("_", "-"))
def _name(line):
    return re.split(r"[=<>!~\[]", line)[0].strip().lower().replace("_", "-")
# The module a program imports is often not what the project is called on PyPI,
# and installing the wrong one is worse than installing nothing: `iris` on PyPI
# is a stub whose only behaviour is to raise and explain that four different
# projects answer to that name, so the attempt dies holding a package it cannot
# use. pipreqs maps some of these and misses others; this is the safety net for
# the ones this portfolio actually imports.
PYPI_NAME = {
    "iris": "scitools-iris",
    "skimage": "scikit-image",
    "skmisc": "scikit-misc",
    "sklearn": "scikit-learn",
    "cv2": "opencv-python",
    "bio": "biopython",
    "pil": "Pillow",
    "scvi": "scvi-tools",
    "yaml": "PyYAML",
    "mdanalysis": "MDAnalysis",
    "imblearn": "imbalanced-learn",
    "dateutil": "python-dateutil",
}
def _pypi(line):
    n = _name(line)
    return PYPI_NAME.get(n, line)
p = pathlib.Path("/ws/instance_requirements.txt")
req = [l.strip() for l in p.read_text().splitlines() if l.strip() and not l.startswith("#")]
skipped_local = [l for l in req if _name(l) in local]
missing = [_pypi(l) for l in req if _name(l) not in have and _name(l) not in local]
# a rename can point at something the base already carries
missing = [l for l in missing if _name(l) not in have]
p.write_text("\n".join(missing))
import sys
print(f"ASSAY_REQS total={len(req)} missing={len(missing)} local={len(skipped_local)}",
      file=sys.stderr)
for l in skipped_local:
    print(f"ASSAY_REQ_IS_LOCAL {l}", file=sys.stderr)
for l in req:
    if _name(l) in PYPI_NAME:
        print(f"ASSAY_REQ_RENAMED {l} -> {PYPI_NAME[_name(l)]}", file=sys.stderr)
ASSAY_FILTER
  if [ -s /ws/instance_requirements.txt ]; then
    # `pip install -r` is all-or-nothing: one package that will not build takes
    # the whole list down with it, so a program that imports one exotic library
    # loses the ordinary ones too and then crashes for a reason that is ours
    # rather than its own. Batch first because it is much faster; on failure,
    # install one at a time and carry on past whatever will not install. What is
    # still missing then shows up as an honest ImportError in the attempt.
    if ! pip install --disable-pip-version-check -q --target=/ws/extra_pkgs \
         -r /ws/instance_requirements.txt 'numpy<2.0' 2>/dev/null; then
      echo "ASSAY_PIP_BATCH_FAILED" >&2
      pip install --disable-pip-version-check -q --target=/ws/extra_pkgs \
        'numpy<2.0' >/dev/null 2>&1 || true
      while IFS= read -r pkg; do
        [ -z "$pkg" ] && continue
        # Carry the numpy pin into every single-package install too. pip with
        # --target cannot see the base site, so it resolves dependencies against
        # the target alone and would happily drop numpy 2 in there, where it
        # shadows the base 1.26.4 that torch and the rest were built against.
        # With the pin stated, a package that insists on numpy 2 fails to resolve
        # and is skipped, which is the failure we can see rather than the one we
        # cannot.
        if pip install --disable-pip-version-check -q --target=/ws/extra_pkgs \
             "$pkg" 'numpy<2.0' >/dev/null 2>&1; then
          echo "ASSAY_PIP_OK $pkg" >&2
        else
          echo "ASSAY_PIP_SKIPPED $pkg" >&2
        fi
      done < /ws/instance_requirements.txt
    fi
  fi
fi
export PYTHONPATH="/ws/extra_pkgs:$PYTHONPATH"
cd /ws && python -m program_to_eval.%(module)s
"""


class SandboxError(RuntimeError):
    pass


class Sandbox:
    def __init__(self, backend: str, image: str, benchmark_dir: str,
                 pip_cache: str | None = None, timeout: int = 900,
                 memory: str = "8g", cpus: str = "2", site_dir: str | None = None,
                 writable_datasets=None):
        # site_dir holds the benchmark's package set, installed with `pip --target`
        # rather than baked into the image: HPC nodes have no root and no fakeroot,
        # so `apt` inside a container build fails and the image cannot be built
        # there. It is bound read-only and prepended to PYTHONPATH.
        if backend not in ("docker", "apptainer"):
            raise SandboxError(f"unknown backend {backend!r}")
        self.backend, self.image = backend, image
        self.benchmark_dir = os.path.abspath(benchmark_dir)
        if not os.path.isdir(os.path.join(self.benchmark_dir, "eval_programs")):
            raise SandboxError(
                f"{self.benchmark_dir} does not look like the benchmark folder "
                "(no eval_programs/). Point this at the unzipped benchmark_verified.")
        self.pip_cache = os.path.abspath(pip_cache) if pip_cache else None
        if self.pip_cache:
            os.makedirs(self.pip_cache, exist_ok=True)
        self.timeout, self.memory, self.cpus = timeout, memory, cpus
        self.writable_datasets = set(writable_datasets or ())
        # Probed once, because an unsupported flag must not cost every attempt.
        self.cgroup_limits = (backend == "apptainer") and self._cgroups_available()
        self.site_dir = os.path.abspath(site_dir) if site_dir else None
        if self.site_dir and not os.path.isdir(self.site_dir):
            raise SandboxError(f"site_dir {self.site_dir} does not exist")

    def _cgroups_available(self) -> bool:
        """Will this apptainer accept --memory here? Asked once, not per attempt."""
        try:
            r = subprocess.run(
                ["apptainer", "exec", "--memory", "512M", self.image, "true"],
                capture_output=True, text=True, timeout=180)
            return r.returncode == 0
        except Exception:                       # noqa: BLE001
            return False

    # ---------------------------------------------------------------- layout
    def make_workspace(self, root: str, program_text: str, module_name: str,
                       dataset_folder: str | None = None) -> str:
        ws = os.path.abspath(root)
        if os.path.exists(ws):
            # The container runtime creates missing bind-mount points itself, owned by
            # root, and then this cannot remove them. Create them ourselves instead, so
            # the workspace stays ours and a repair round can rebuild it.
            shutil.rmtree(ws, ignore_errors=True)
            if os.path.exists(ws):
                raise SandboxError(
                    f"cannot clear workspace {ws}; a container left a root-owned path "
                    "behind. Remove it and re-run this pair.")
        os.makedirs(os.path.join(ws, "program_to_eval"))
        os.makedirs(os.path.join(ws, "pred_results"))
        os.makedirs(os.path.join(ws, "benchmark"), exist_ok=True)
        # pip unpacks into TMPDIR. Under --containall that is a small in-memory
        # overlay and the install dies with "No space left on device" while the
        # filesystem the workspace sits on has terabytes free.
        os.makedirs(os.path.join(ws, "tmp"), exist_ok=True)
        # $HOME for the container; see _argv for why it cannot be the default one.
        os.makedirs(os.path.join(ws, "home", ".cache"), exist_ok=True)
        os.makedirs(os.path.join(ws, "home", ".mpl"), exist_ok=True)
        open(os.path.join(ws, "program_to_eval", "__init__.py"), "w").close()
        with open(os.path.join(ws, "program_to_eval", f"{module_name}.py"), "w") as fh:
            fh.write(program_text)
        self._stage_writable_dataset(ws, dataset_folder)
        return ws

    def _stage_writable_dataset(self, ws: str, folder: str | None) -> None:
        """Give this attempt its own copy of one dataset folder.

        A few tasks ship loaders that write inside their own data directory --
        oggm untars a glacier archive into it, and one loader calls .move() on
        it. Against a read-only mount they die, every agent alike, and the
        analysis reads the resulting column of zeros as a very hard task.

        Making the shared mount writable is not the answer: across 4 080
        attempts one attempt would change the data a later attempt sees, which
        is the property the read-only mount exists to protect. A fresh per-
        attempt copy keeps that property exactly and costs nothing here -- the
        folders that need it are 52 MB and 1.4 MB.

        Which folders these are is a measured list, not a guess: it comes from
        running the benchmark's own reference solutions (see assay_goldcheck.py).
        """
        if not folder or folder not in self.writable_datasets:
            return
        src = os.path.join(self.benchmark_dir, "datasets", folder)
        if not os.path.isdir(src):
            raise SandboxError(
                f"{folder!r} is listed as needing a writable copy but "
                f"{src} does not exist")
        dst = os.path.join(ws, "_rw_datasets", folder)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copytree(src, dst)

    # ------------------------------------------------------------------ exec
    def _staged(self, ws: str):
        """Per-attempt writable dataset copies, as (folder name, host path).

        Mounted AFTER the read-only datasets bind so they shadow their own
        subdirectory and nothing else; the rest of the tree stays read-only, and
        eval_programs and gold_programs stay absent from the solver scope
        entirely. Discovered from the workspace rather than passed around, so a
        repair round that rebuilds the workspace cannot forget them.
        """
        root = os.path.join(ws, "_rw_datasets")
        if not os.path.isdir(root):
            return []
        return [(n, os.path.join(root, n)) for n in sorted(os.listdir(root))
                if os.path.isdir(os.path.join(root, n))]

    def _argv(self, ws: str, script: str, writable_benchmark: bool,
              env: dict | None = None, scope: str = "full") -> list[str]:
        """scope: 'datasets' for solver runs, 'full' for evaluation runs."""
        ro = "" if writable_benchmark else ":ro"
        if scope == "datasets":
            src = os.path.join(self.benchmark_dir, "datasets")
            dst = "/ws/benchmark/datasets"
        elif scope == "full":
            src, dst = self.benchmark_dir, "/ws/benchmark"
        else:
            raise SandboxError(f"unknown mount scope {scope!r}")
        env = dict(env or {})
        env.setdefault("ASSAY_PIP_INSTALL", os.environ.get("ASSAY_PIP_INSTALL", "1"))
        env.setdefault("PYTHONPATH", "/ws:/opt/assay_site" if self.site_dir else "/ws")
        env.setdefault("MPLBACKEND", "Agg")
        env.setdefault("TMPDIR", "/ws/tmp")
        # Several scientific packages cache or download into $HOME the moment they
        # are imported -- salem fetches its demo shapefiles, matplotlib builds a
        # font cache, astropy and oggm keep working directories there. Inside the
        # container $HOME is a small in-memory overlay, so the import dies with
        # "No space left on device" while the filesystem holding the workspace has
        # terabytes free. Point HOME at the workspace, where there is room and
        # where it is thrown away with the rest of the attempt.
        if self.backend == "docker":
            env.setdefault("HOME", "/ws/home")
        env.setdefault("XDG_CACHE_HOME", "/ws/home/.cache")
        env.setdefault("MPLCONFIGDIR", "/ws/home/.mpl")
        env.setdefault("PIP_CACHE_DIR", "/root/.cache/pip" if self.pip_cache else "/ws/tmp/pipcache")
        if self.site_dir:
            env.setdefault("PATH", "/opt/assay_site/bin:/usr/local/bin:/usr/bin:/bin")
        if self.backend == "docker":
            argv = ["docker", "run", "--rm", "-i",
                    "--memory", self.memory, "--cpus", self.cpus,
                    "-v", f"{ws}:/ws",
                    "-v", f"{src}:{dst}{ro}", "-w", "/ws"]
            for k, v in env.items():
                argv += ["-e", f"{k}={v}"]
            if self.pip_cache:
                argv += ["-v", f"{self.pip_cache}:/root/.cache/pip"]
            if self.site_dir:
                argv += ["-v", f"{self.site_dir}:/opt/assay_site:ro"]
            for name, path in self._staged(ws):
                argv += ["-v", f"{path}:/ws/benchmark/datasets/{name}"]
            return argv + [self.image, "bash", "-lc", script]
        # Apptainer refuses to take HOME through --env ("Overriding HOME
        # environment variable with APPTAINERENV_HOME is not permitted") and
        # leaves it pointing at the real home directory, which --containall does
        # not even mount. Anything that caches on import then writes into the
        # writable-tmpfs overlay, and that overlay is 16 MB: salem's sample-data
        # download died there with "No space left on device" while /ws had
        # terabytes. --home is the flag apptainer does honour.
        home = os.path.join(ws, "home")
        argv = ["apptainer", "exec", "--containall", "--writable-tmpfs",
                "--home", f"{home}:/ws/home",
                "--bind", f"{ws}:/ws",
                "--bind", f"{src}:{dst}{ro}"]
        # `memory` and `cpus` were only ever applied on the docker path, so on the
        # cluster a task program could take the whole node allocation with it.
        # It did: most shards of the first run ended in OUT_OF_MEMORY, with SLURM
        # killing container subprocesses. The data survived because each kill hit
        # one program, but an unbounded program is a program that can take a shard
        # down. Needs cgroups delegation, which not every site grants, so a
        # rejection degrades to the old unbounded behaviour rather than failing
        # the attempt.
        if self.cgroup_limits:
            if self.memory:
                argv += ["--memory", self.memory]
            if self.cpus:
                argv += ["--cpus", str(self.cpus)]
        for name, path in self._staged(ws):
            argv += ["--bind", f"{path}:/ws/benchmark/datasets/{name}"]
        if self.pip_cache:
            argv += ["--bind", f"{self.pip_cache}:/root/.cache/pip"]
        if self.site_dir:
            argv += ["--bind", f"{self.site_dir}:/opt/assay_site:ro"]
        for k, v in env.items():
            argv += ["--env", f"{k}={v}"]
        return argv + ["--pwd", "/ws", self.image, "bash", "-lc", script]

    def run_program(self, ws: str, module_name: str, timeout: int | None = None) -> dict:
        """Install what the program imports, then run it. Never raises on the
        program's own failure: a crash is data, not an error."""
        script = INSTALL_AND_RUN % {"module": module_name}
        # scope='datasets': the solver never gets a path to a reference answer.
        return self._exec(self._argv(ws, script, False, scope="datasets"), timeout)

    def run_command(self, ws: str, shell: str, timeout: int | None = None,
                    writable_benchmark: bool = False, env: dict | None = None) -> dict:
        """Run a command of OURS in the same image. `env` carries settings such
        as the grader's model; the agent's program never runs in one of these,
        so a credential passed here is not exposed to generated code."""
        return self._exec(self._argv(ws, shell, writable_benchmark, env, scope="full"), timeout)

    def _exec(self, argv: list[str], timeout: int | None) -> dict:
        t0 = time.time()
        try:
            p = subprocess.run(argv, capture_output=True, text=True,
                               timeout=timeout or self.timeout)
            return {"exit_code": p.returncode, "stdout": p.stdout, "stderr": p.stderr,
                    "timed_out": False, "seconds": round(time.time() - t0, 1)}
        except subprocess.TimeoutExpired as e:
            return {"exit_code": -1,
                    "stdout": (e.stdout or b"").decode() if isinstance(e.stdout, bytes) else (e.stdout or ""),
                    "stderr": "The program fails to finish execution within "
                              f"{timeout or self.timeout} seconds.",
                    "timed_out": True, "seconds": round(time.time() - t0, 1)}

    def outputs(self, ws: str) -> dict:
        """Files the program produced, as name -> (size, kind). Contents are read
        by the caller; verifiers see values, never the reference."""
        out = {}
        root = os.path.join(ws, "pred_results")
        for dirpath, _, names in os.walk(root):
            for n in names:
                full = os.path.join(dirpath, n)
                rel = os.path.relpath(full, ws)
                out[rel] = {"bytes": os.path.getsize(full),
                            "kind": os.path.splitext(n)[1].lower().lstrip(".")}
        return out

    def assert_solver_cannot_see_gold(self, ws: str) -> dict:
        """Prove it rather than assert it: list, from inside a SOLVER container,
        the paths that must not exist. Called before a run and recorded."""
        probe = ("for p in /ws/benchmark/gold_programs /ws/benchmark/eval_programs "
                 "/ws/benchmark/scoring_rubrics; do "
                 "if [ -e \"$p\" ]; then echo \"VISIBLE $p\"; fi; done; "
                 "ls /ws/benchmark 2>/dev/null; "
                 "find /ws/benchmark -maxdepth 2 -name '*gold*' 2>/dev/null | head -5")
        r = self._exec(self._argv(ws, probe, False, scope="datasets"), 120)
        leaked = [l for l in r["stdout"].splitlines() if l.startswith("VISIBLE") or "gold" in l]
        if leaked:
            raise SandboxError(
                "the solver container can see reference material: " + "; ".join(leaked[:5]))
        return {"visible_under_benchmark": sorted(set(r["stdout"].split())), "checked": True}

    def selftest(self) -> str:
        r = self._exec(self._argv(os.getcwd(), "python -c 'import sys; print(sys.version.split()[0])'", False), 120)
        if r["exit_code"] != 0:
            raise SandboxError(f"{self.backend} cannot run {self.image}: {r['stderr'][:200]}")
        return r["stdout"].strip()

"""Clone MPAS at a ref and build it. One build per (commit, scorep)."""

import hashlib
import os
import shutil
import subprocess
from pathlib import Path

from . import REPO, SetupError, render
from .config import DEFAULT_MACHINE, load_machines

DEFAULT_SOURCE = REPO / "MPAS-Model"
STAMP = ".build-ok"
# Applied to the clone of an experiment that sets `diagnostics: true`: MPAS then writes every
# rank's timer totals (when MPAS_RANK_TIMERS is set), which diag-report.py reads.
DIAG_PATCH = REPO / "config" / "diag" / "mpas-rank-timers.patch"

# `module` is a shell function, so loading modules and building has to happen
# in a single bash process. $1 is the clone, $2 the file that defines `module`
# on this machine, $3 the MPAS modulefile name, $4 the "wrapper=compiler ..." pairs to
# verify (may be empty). MPAS's build.sh reads the modulefile in the clone's own
# modulefiles/ directory.
BUILD_SCRIPT = """
type module >/dev/null 2>&1 || source "$2"
set -e
module use "$1/modulefiles"
module load "mpas/$3"
for pair in $4; do
  w=${pair%%=*}; c=${pair#*=}
  if ! { "$w" -show; "$w" --version; } 2>&1 | grep -qiw -- "$c"; then
    echo "ERROR: after loading mpas/$3, '$w' does not call $c:" >&2
    "$w" -show >&2 || true
    exit 1
  fi
  echo "  $w -> $c"
done
cd "$1"
./build.sh
"""


def git(*args, cwd=REPO, check=True):
    r = subprocess.run(["git", *args], cwd=str(cwd),
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                       universal_newlines=True)
    if check and r.returncode:
        raise SetupError(f"git {' '.join(args)} failed in {cwd}:\n{r.stderr.strip()}")
    return r


def pinned_commit():
    """The MPAS commit this repo's submodule is pinned to."""
    r = git("rev-parse", "HEAD:MPAS-Model", check=False)
    if r.returncode:
        raise SetupError("No 'mpas.ref' given and the MPAS-Model submodule pin "
                         f"could not be read: {r.stderr.strip()}")
    return r.stdout.strip()


def resolve_ref(source, ref):
    """Return the full SHA for ref (branch, tag, or hash) in the source repo."""
    source = Path(source)
    if not (source / ".git").exists() and not (source / "objects").exists():
        raise SetupError(
            f"MPAS source '{source}' is not a git repository. Run "
            "`git submodule update --init`, or set 'mpas.repo' in the setup YAML.")
    # Prefer the remote-tracking branch; submodules rarely have local branches.
    candidates = [f"origin/{ref}", ref]

    def lookup():
        for c in candidates:
            r = git("rev-parse", "--verify", "--quiet", f"{c}^{{commit}}",
                    cwd=source, check=False)
            if r.returncode == 0:
                return r.stdout.strip()

    sha = lookup()
    if sha is None:
        print(f"  '{ref}' not found locally in {source}; fetching...")
        git("fetch", "--tags", "origin", cwd=source, check=False)
        sha = lookup()
    if sha is None:
        raise SetupError(f"Cannot resolve MPAS ref '{ref}' in '{source}'.")
    return sha


def resolve(exp):
    """Return (source repo, full SHA) for an experiment's MPAS spec."""
    source = Path(exp.mpas_repo).expanduser() if exp.mpas_repo else DEFAULT_SOURCE
    sha = resolve_ref(source, exp.mpas_ref) if exp.mpas_ref else pinned_commit()
    return source, sha


def build_dir(study_dir, sha, tag, machine=DEFAULT_MACHINE):
    """`tag` is Experiment.tag; experiments with the same tag and machine share a build.
    The default machine keeps the plain name so existing builds are still found."""
    suffix = "" if machine == DEFAULT_MACHINE else f"-{machine}"
    return Path(study_dir) / "builds" / f"{sha[:12]}-{tag}{suffix}"


def mpas_bin(bdir):
    return Path(bdir) / "build" / "bin" / "mpas_atmosphere"


def patch_digest(patch):
    return hashlib.sha256(Path(patch).read_bytes()).hexdigest()


def stamp_text(sha, patches=(), fflags=""):
    """What a finished build's stamp holds: the commit, any patches and any extra Fortran
    flags (so that a changed one is not mistaken for the build that has it). Plain builds
    keep the plain form."""
    return (sha + "\n" + "".join(f"patch {Path(p).name} {patch_digest(p)}\n" for p in patches)
            + (f"fflags {fflags}\n" if fflags else ""))


def is_built(bdir, sha, patches=(), fflags=""):
    stamp = Path(bdir) / STAMP
    return stamp.exists() and stamp.read_text() == stamp_text(sha, patches, fflags)


def ensure_build(bdir, source, sha, scorep, rebuild=False, machine=DEFAULT_MACHINE, patches=(),
                 fflags=""):
    """Clone and build unless a finished build already exists. `patches` are applied to the
    clone (git apply) before it is built. `fflags` is exported as FFLAGS, which CMake takes as
    the initial CMAKE_Fortran_FLAGS (they come before the flags MPAS and Release add)."""
    bdir = Path(bdir)
    if is_built(bdir, sha, patches, fflags) and not rebuild:
        print(f"  Reusing build {bdir.name}")
        return
    if bdir.exists():
        shutil.rmtree(bdir)
    print(f"  Cloning {source} @ {sha[:12]} -> {bdir}")
    bdir.parent.mkdir(parents=True, exist_ok=True)
    git("clone", "--quiet", "--no-checkout", str(source), str(bdir))
    git("checkout", "--quiet", sha, cwd=bdir)
    # MPAS keeps its physics packages in nested submodules. A plain clone leaves
    # them as empty directories, which CMake takes as already checked out.
    print("  Initializing MPAS submodules")
    git("submodule", "update", "--init", "--recursive", "--quiet", cwd=bdir)

    for patch in patches:
        print(f"  Applying {Path(patch).name}")
        r = git("apply", "--check", str(patch), cwd=bdir, check=False)
        if r.returncode:
            raise SetupError(f"{Path(patch).name} does not apply to MPAS {sha[:12]} "
                             f"(it is written for MPAS-v8.4.2-1.19):\n{r.stderr.strip()}")
        git("apply", str(patch), cwd=bdir)

    # build.sh reads the modulefile in the clone, so the rendered one goes there.
    m = load_machines()[machine]
    mod = bdir / "modulefiles" / "mpas" / f"{m.module}.lua"
    mod.parent.mkdir(parents=True, exist_ok=True)
    mod.write_text(render.modulefile(scorep, machine))

    print(f"  Building {bdir.name} ({'with' if scorep else 'without'} Scorep wrappers)"
          + (f", FFLAGS={fflags}" if fflags else ""))
    env = {**os.environ, "FFLAGS": fflags} if fflags else None
    subprocess.run(["bash", "-c", BUILD_SCRIPT, "build", str(bdir), m.lmod_init, m.module,
                    " ".join(f"{w}={c}" for w, c in m.wrapper_compilers)],
                   check=True, env=env)
    if not mpas_bin(bdir).exists():
        raise SetupError(f"Build finished but {mpas_bin(bdir)} does not exist.")
    (bdir / STAMP).write_text(stamp_text(sha, patches, fflags))

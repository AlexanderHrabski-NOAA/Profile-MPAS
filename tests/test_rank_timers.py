"""The MPAS patch for per-rank timers: it applies, its new routines work, and the report reads them.

The full MPAS can't be built in a test, so the patch is applied to copies of the two files it
changes (from the MPAS-Model submodule), and the routines it adds are compiled with a small
harness and run on 8 MPI ranks. Skipped without the submodule or an MPI Fortran compiler.
"""

import importlib.util
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parent.parent
PATCH = SRC / "config" / "diag" / "mpas-rank-timers.patch"
FRAMEWORK = SRC / "MPAS-Model" / "src" / "framework"

spec = importlib.util.spec_from_file_location("diag_report", SRC / "diag-report.py")
diag_report = importlib.util.module_from_spec(spec)
spec.loader.exec_module(diag_report)

needs_mpas = pytest.mark.skipif(not (FRAMEWORK / "mpas_timer.F").exists(),
                                reason="MPAS-Model submodule not checked out")
needs_mpi = pytest.mark.skipif(
    not (shutil.which("mpif90") and shutil.which("mpirun")), reason="no MPI Fortran compiler")


@pytest.fixture(scope="module")
def patched(tmp_path_factory):
    d = tmp_path_factory.mktemp("patched")
    (d / "src" / "framework").mkdir(parents=True)
    for f in ("mpas_timer.F", "mpas_dmpar.F", "mpas_timer_types.inc"):
        shutil.copy(FRAMEWORK / f, d / "src" / "framework" / f)
    subprocess.run(["git", "apply", str(PATCH)], cwd=d, check=True)
    return d / "src" / "framework"


@needs_mpas
def test_patch_applies_and_is_the_only_change(patched):
    new = (patched / "mpas_timer.F").read_text()
    old = (FRAMEWORK / "mpas_timer.F").read_text()
    assert new != old and "mpas_timer_rank_times_open()" in new and "_close()" in new
    assert (patched / "mpas_timer_rank_times.inc").exists()
    # the one existing MPI import list that needs MPI_Gather for the mpi_f08 bindings
    assert "MPI_Allreduce, MPI_Gather," in (patched / "mpas_dmpar.F").read_text()
    # git apply --check against the real submodule must also pass (it is not modified)
    subprocess.run(["git", "-C", str(SRC / "MPAS-Model"), "apply", "--check", str(PATCH)], check=True)


def build_harness(patched, tmp):
    dmpar = (patched / "mpas_dmpar.F").read_text()
    start = dmpar.index("   subroutine mpas_dmpar_gather_real8")
    end = dmpar.index("end subroutine mpas_dmpar_gather_char16") + len("end subroutine mpas_dmpar_gather_char16!}}}")
    (tmp / "gather.inc").write_text(dmpar[start:end] + "\n")
    lines = (patched / "mpas_timer.F").read_text().splitlines()
    i = next(n for n, l in enumerate(lines) if "logical :: rank_timers_on" in l)
    (tmp / "decls.inc").write_text("\n".join(lines[i:i + 4]) + "\n")
    shutil.copy(patched / "mpas_timer_types.inc", tmp)
    shutil.copy(patched / "mpas_timer_rank_times.inc", tmp)
    shutil.copy(SRC / "tests" / "fortran" / "rank_timers_harness.F90", tmp)
    # -fconvert=big-endian as in MPAS's own Makefile (the Intel flag is -convert big_endian);
    # without it the test would not notice the byte order of the file.
    subprocess.run(["mpif90", "-cpp", "-D_MPI", "-fconvert=big-endian", "-I.", "-o", "harness",
                    "rank_timers_harness.F90"],
                   cwd=tmp, check=True)


def run_harness(tmp, env_extra):
    env = {k: v for k, v in os.environ.items() if k != "MPAS_RANK_TIMERS"}
    env.update(env_extra)
    wrapper = 'export SLURMD_NODENAME=c6n000$(( ${OMPI_COMM_WORLD_RANK:-${PMI_RANK:-0}} / 4 )); exec ./harness'
    return subprocess.run(["mpirun", "--oversubscribe", "-n", "8", "bash", "-c", wrapper],
                          cwd=tmp, env=env, capture_output=True, text=True, timeout=120)


@needs_mpas
@needs_mpi
def test_rank_timers_are_written_and_read(patched, tmp_path):
    build_harness(patched, tmp_path)
    (tmp_path / "out").mkdir()
    r = run_harness(tmp_path, {"MPAS_RANK_TIMERS": "out/rt"})
    assert r.returncode == 0, r.stdout + r.stderr
    hosts, timers, data = diag_report.read_rank_timers(tmp_path / "out" / "rt")
    assert hosts == ["c6n0000"] * 4 + ["c6n0001"] * 4
    assert timers == [(1, "total time"), (1, "initialize"), (1, "time integration"),
                      (3456, "time integration/mp_wsm6")]
    wsm6 = data[3]
    totals = wsm6[0::2]
    assert totals[4] == pytest.approx(20.004) and totals[5] == pytest.approx(2.5 * 20.005)
    assert wsm6[2 * 5 + 1] == pytest.approx(2.5 * 20.005 / 3456)        # slowest call, in column 2
    assert data[1][0::2][7] == pytest.approx(10.007)


@needs_mpas
@needs_mpi
def test_rank_timers_off_by_default_and_with_zero(patched, tmp_path):
    build_harness(patched, tmp_path)
    for extra in ({}, {"MPAS_RANK_TIMERS": "0"}):
        r = run_harness(tmp_path, extra)
        assert r.returncode == 0, r.stdout + r.stderr
        assert not list(tmp_path.glob("rank_timers.*")) and not list(tmp_path.glob("out/*"))
    r = run_harness(tmp_path, {"MPAS_RANK_TIMERS": "1"})          # "1" means ./rank_timers
    assert r.returncode == 0 and (tmp_path / "rank_timers.bin").exists()


def synth(prefix, nranks=64, ranks_per_node=8, slow_node=None, timers=None, big_endian=True):
    """Write rank_timers.txt/.bin as the patched MPAS would (big-endian, like all of its output)."""
    import sys
    from array import array
    timers = timers or ["total time", "initialize", "time integration", "time integration/physics_get_tend",
                        "time integration/microphysics/mp_wsm6", "time integration/atm_advance_scalars",
                        "time integration/atm_advance_scalars_mono", "time integration/atm_compute_dyn_tend"]
    lines = ["# x", f"nranks {nranks}"]
    lines += [f"H {r} c6n{r // ranks_per_node:04d}" for r in range(nranks)]
    raw = array("d")
    for t, path in enumerate(timers, 1):
        lines.append(f"T {t} 3456 {path}")
        for r in range(nranks):
            base = 100.0 if t == 1 else 20.0 + t
            slow = slow_node is not None and r // ranks_per_node == slow_node and t >= 4
            raw.extend([base * (2.5 if slow else 1.0) + 0.01 * (r % 7), 0.02])
    lines.append(f"END {len(timers)}")
    Path(str(prefix) + ".txt").write_text("\n".join(lines) + "\n")
    if big_endian and sys.byteorder == "little":
        raw.byteswap()
    Path(str(prefix) + ".bin").write_bytes(raw.tobytes())


def test_report_finds_the_slow_node(tmp_path):
    synth(tmp_path / "rank_timers", slow_node=3)
    out = []
    hosts = diag_report.rank_timers_report(tmp_path / "rank_timers", out.append)
    text = "\n".join(out)
    assert hosts == {"c6n0003"}
    assert "8 rank(s) slow in at least" in text and "1 node(s)" in text


def test_report_flags_nothing_when_balanced_or_incomplete(tmp_path):
    synth(tmp_path / "rank_timers")
    out = []
    assert diag_report.rank_timers_report(tmp_path / "rank_timers", out.append) == set()
    assert "no rank is slow" in "\n".join(out)
    Path(tmp_path / "rank_timers.txt").write_text("nranks 4\n")      # run died before END
    out = []
    assert diag_report.rank_timers_report(tmp_path / "rank_timers", out.append) == set()
    assert "incomplete" in "\n".join(out)


def test_report_reads_either_byte_order_and_refuses_garbage(tmp_path):
    for big in (True, False):
        synth(tmp_path / f"rt{big}", slow_node=3, big_endian=big)
        out = []
        assert diag_report.rank_timers_report(tmp_path / f"rt{big}", out.append) == {"c6n0003"}
    # bytes that are not doubles of seconds in either order, as when a file is misread
    synth(tmp_path / "bad", big_endian=True)
    raw = (tmp_path / "bad.bin").read_bytes()
    (tmp_path / "bad.bin").write_bytes(bytes((b * 37 + 11) % 256 for b in raw))
    out = []
    assert diag_report.rank_timers_report(tmp_path / "bad", out.append) == set()
    assert "not plausible seconds" in "\n".join(out)

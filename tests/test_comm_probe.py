import shutil
import subprocess
from pathlib import Path

import pytest

from mpas_profile import SetupError, commprobe

SRC = Path(__file__).resolve().parent.parent
needs_mpi = pytest.mark.skipif(
    not (shutil.which("mpicc") and shutil.which("mpirun")), reason="no MPI C compiler")


def stage(tmp_path, **kw):
    args = dict(machine_key="gaeac6", nodes=4, tasks_per_node=192, label="hybrid", account="acct",
                qos=None, walltime="00:20:00", overrides={}, unset=None, check_fs=False,
                root=tmp_path)
    args.update(kw)
    return commprobe.stage(**args)


def test_gaea_job_card(tmp_path):
    job = (stage(tmp_path) / "job.probe").read_text()
    assert "#SBATCH --account=acct\n#SBATCH --qos=normal\n" in job
    assert "#SBATCH --clusters=c6\n#SBATCH --partition=batch\n#SBATCH --nodes=4\n" in job
    assert "#SBATCH --job-name=commprobe-hybrid-n4\n" in job
    assert "module load mpas/gaeac6.intel" in job and "I_MPI" not in job
    assert "\nexport FI_CXI_RX_MATCH_MODE=hybrid\n" in job
    assert "\nexport FI_CXI_OFLOW_BUF_SIZE=52428800\n" in job
    assert ("srun -N 4 --tasks-per-node=192 --cpus-per-task=1 --hint=nomultithread "
            "--cpu-bind=cores ./comm-probe 192 > probe.out") in job
    assert (tmp_path / "hybrid" / "n4x192" / "comm-probe.c").is_file()
    assert (tmp_path / "hybrid" / "n4x192" / "modulefiles/mpas/gaeac6.intel.lua").is_file()


def test_env_override_and_unset(tmp_path):
    job = (stage(tmp_path, label="sw", overrides={"FI_CXI_RX_MATCH_MODE": "software"},
                 unset=["FI_CXI_OFLOW_BUF_SIZE"]) / "job.probe").read_text()
    assert "export FI_CXI_RX_MATCH_MODE=software\n" in job and "hybrid" not in job
    assert "FI_CXI_OFLOW_BUF_SIZE" not in job


def test_refusals(tmp_path):
    stage(tmp_path)
    with pytest.raises(SetupError, match="already exists"):
        stage(tmp_path)
    stage(tmp_path, overwrite=True)                                   # -o replaces it
    with pytest.raises(SetupError, match="at least 8"):
        stage(tmp_path, tasks_per_node=4, label="x")
    with pytest.raises(SetupError, match="account"):
        stage(tmp_path, account=None, label="y")                      # Gaea has no default account
    with pytest.raises(SetupError, match="--env wants"):
        commprobe.parse_env(["oops"])
    with pytest.raises(SetupError, match="only mount /gpfs/f6"):      # off the compute file system
        stage(tmp_path, check_fs=True, label="z")


def run_probe(tmp_path, ranks, tpn):
    exe = tmp_path / "comm-probe"
    subprocess.run(["mpicc", "-O2", "-Wall", "-o", str(exe), str(SRC / "config/commprobe/comm-probe.c")],
                   check=True)
    r = subprocess.run(["mpirun", "--oversubscribe", "-n", str(ranks), str(exe), str(tpn)],
                       capture_output=True, text=True, timeout=180)
    assert r.returncode == 0, r.stdout + r.stderr
    d = tmp_path / f"run{ranks}"
    d.mkdir()
    (d / "probe.out").write_text(r.stdout)
    return d


@needs_mpi
def test_probe_runs_and_every_message_arrives(tmp_path):
    res = commprobe.read_results(run_probe(tmp_path, 24, 8) / "probe.out")      # 3 "nodes"
    names = {(k[0], k[1]) for k in res}
    assert {("pingpong", 8), ("pingpong", 1 << 20), ("allreduce", 8), ("barrier", 0),
            ("exch_near", 8192), ("exch_far", 8192), ("exch_far", 65536), ("exch_halo", 8192),
            ("exch_halo", 65536), ("exch_halo", 262144)} == names
    assert all(r["errors"] == "0" for r in res.values())
    assert all(float(r["median"]) > 0 for r in res.values())
    assert res[("exch_near", 8192)]["nbr"] == "6-6" and res[("exch_halo", 8192)]["nbr"] == "8-8"


@needs_mpi
def test_one_node_skips_inter_node_tests(tmp_path):
    d = run_probe(tmp_path, 8, 8)
    text = (d / "probe.out").read_text()
    assert text.count("SKIP test=") == 5 and "RESULT test=exch_near" in text
    assert "pingpong" not in text


def probe_out(path, scale, bad=False):
    lines = ["# comm-probe"]
    for test, nbytes, med in (("allreduce", 8, 20.0), ("exch_halo", 65536, 300.0)):
        lines.append(f"RESULT test={test} bytes={nbytes} nbr=0-8 iters=100 ranks=100 min={med * scale / 2} "
                     f"median={med * scale} max={med * scale * 1.5} slowest=37@c6n0044 "
                     f"errors={3 if bad else 0}")
    path.mkdir(parents=True)
    (path / "probe.out").write_text("\n".join(lines) + "\n")
    (path / "env.txt").write_text("FI_CXI_RX_MATCH_MODE=hybrid\nSLURM_JOB_ID=1\n")


def test_report_compares_runs_and_flags_wrong_messages(tmp_path):
    probe_out(tmp_path / "hybrid" / "n176x192", 1.0)
    probe_out(tmp_path / "hybrid" / "n256x192", 2.5, bad=True)
    out = []
    assert commprobe.report([tmp_path / "hybrid"], out.append) == 0
    text = "\n".join(out)
    assert "hybrid/n176x192" in text and "hybrid/n256x192" in text
    assert "exch_halo 64 KB" in text and "750.0 (   1125.0)" in text
    assert "MESSAGES ARRIVED WRONG" in text and "c6n0044" in text
    assert "FI_CXI_RX_MATCH_MODE=hybrid" in text and "SLURM_JOB_ID" not in text
    assert commprobe.report([tmp_path / "empty"], out.append) == 1

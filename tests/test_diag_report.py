import importlib.util
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_rank_timers import synth  # noqa: E402
spec = importlib.util.spec_from_file_location("diag_report", SRC / "diag-report.py")
diag_report = importlib.util.module_from_spec(spec)
spec.loader.exec_module(diag_report)


def probe_file(path, slow_node=None, shared_cpu_node=None, mhz=2800):
    """4 nodes x 8 ranks; `slow_node` runs its work 2.5x slower and has less bandwidth."""
    lines = []
    for n in range(4):
        host = f"c6n{n:04d}"
        for r in range(8):
            slow = host == slow_node
            cpu = 0 if host == shared_cpu_node and r == 1 else r
            lines.append(f"{host} {n * 8 + r} {cpu} 1 {0.66 * (2.5 if slow else 1):.4f} "
                         f"{0.67 * (2.5 if slow else 1):.4f} {2.4 / (2.5 if slow else 1):.3f} "
                         f"{2.3 / (2.5 if slow else 1):.3f} {mhz}")
    path.write_text("\n".join(lines) + "\n")


def monitor_file(path, mhz=2800, busy=None, io_ranks=0, other_d=0, old_format=False, samples=6):
    rows = []
    for i in range(samples):
        top = f"{busy}" if busy else "1.0:systemd"
        t = 1700000000 + 15 * i
        if old_format:     # first version: one D-state count for every process, no MPAS column
            rows.append(f"{t}\t191.0\t300000000\t{mhz}\t{io_ranks + other_d}\t0.10\t{top} ")
        else:
            rows.append(f"{t}\t191.0\t300000000\t{mhz}\t{other_d}\t0.10\t{io_ranks}\t{top} ")
    path.write_text("\n".join(rows) + "\n")


def run(tmp_path):
    out = []
    suspects = diag_report.report(tmp_path, out=out.append)
    return suspects, "\n".join(out)


def test_clean_run_flags_nothing(tmp_path):
    d = tmp_path / "diag"
    (d / "monitor").mkdir(parents=True)
    probe_file(d / "probe.pre.txt")
    for n in range(4):
        monitor_file(d / "monitor" / f"c6n{n:04d}.log")
    suspects, text = run(tmp_path)
    assert not suspects and "suspects: none" in text


def test_slow_node_found_by_probe_and_clock(tmp_path):
    d = tmp_path / "diag"
    (d / "monitor").mkdir(parents=True)
    probe_file(d / "probe.pre.txt", slow_node="c6n0002")
    for n in range(4):
        monitor_file(d / "monitor" / f"c6n{n:04d}.log", mhz=1500 if n == 2 else 2800)
    suspects, text = run(tmp_path)
    assert set(suspects) == {"c6n0002"}
    assert suspects["c6n0002"] == ["probe", "monitor"]
    assert "clock 1500 MHz" in text


def test_ranks_sharing_a_cpu_and_busy_daemon(tmp_path):
    d = tmp_path / "diag"
    (d / "monitor").mkdir(parents=True)
    probe_file(d / "probe.pre.txt", shared_cpu_node="c6n0001")
    for n in range(4):
        monitor_file(d / "monitor" / f"c6n{n:04d}.log", busy="85.0:kswapd0" if n == 3 else None)
    suspects, text = run(tmp_path)
    assert set(suspects) == {"c6n0001", "c6n0003"}
    assert "kswapd0" in text


def test_missing_files_are_reported_not_fatal(tmp_path):
    suspects, text = run(tmp_path)
    assert not suspects and "probe (before MPAS): missing" in text


def test_mpas_ranks_waiting_on_io_are_not_suspects(tmp_path):
    """Ranks blocked reading files are in D state; that is I/O wait, not a fault."""
    d = tmp_path / "diag"
    (d / "monitor").mkdir(parents=True)
    probe_file(d / "probe.pre.txt")
    for n in range(4):
        monitor_file(d / "monitor" / f"c6n{n:04d}.log", io_ranks=190, samples=20)
    suspects, text = run(tmp_path)
    assert not suspects
    assert "I/O wait" in text and "median node 300 s" in text and "4 of 4 nodes" in text


def test_old_monitor_logs_are_read_but_not_flagged_for_d_state(tmp_path):
    d = tmp_path / "diag"
    (d / "monitor").mkdir(parents=True)
    for n in range(4):
        monitor_file(d / "monitor" / f"c6n{n:04d}.log", io_ranks=180, old_format=True)
    suspects, text = run(tmp_path)
    assert not suspects and "I/O wait" in text


def test_other_processes_stuck_in_io_and_one_off_busy_samples(tmp_path):
    d = tmp_path / "diag"
    (d / "monitor").mkdir(parents=True)
    monitor_file(d / "monitor" / "c6n0000.log", other_d=12)                  # hung mount?
    monitor_file(d / "monitor" / "c6n0001.log")
    (d / "monitor" / "c6n0001.log").write_text(
        (d / "monitor" / "c6n0001.log").read_text().replace("1.0:systemd", "90.0:rpm", 1))   # once
    suspects, text = run(tmp_path)
    assert set(suspects) == {"c6n0000"}
    assert "uninterruptible I/O in 6 samples" in text


def test_rank_timers_with_nothing_above_the_threshold_says_why(tmp_path):
    synth(tmp_path / "rank_timers", timers=["total time", "a", "b"])
    from array import array
    (tmp_path / "rank_timers.bin").write_bytes(array("d", [0.05] * (3 * 64 * 2)).tobytes())
    out = []
    assert diag_report.rank_timers_report(tmp_path / "rank_timers", out.append) == set()
    assert "no timer reached a median rank" in "\n".join(out) and "data is wrong" in "\n".join(out)


def test_time_budget_finds_the_pacing_rank_and_the_floor(tmp_path):
    """integration = 100 s everywhere; rank 7 computes 70 s (so it never waits), the rest ~40 s."""
    from array import array
    import sys
    paths = ["total time", "time integration", "time integration/a", "time integration/b",
             "time integration/a/c"]            # the nested timer is inside 'a' and must not be added again
    n = 16
    lines = ["# x", f"nranks {n}"] + [f"H {r} c6n{r // 8:04d}" for r in range(n)]
    raw = array("d")
    for t, path in enumerate(paths, 1):
        lines.append(f"T {t} 10 {path}")
        for r in range(n):
            total = {"total time": 150.0, "time integration": 100.0, "time integration/a": 25.0 + 0.1 * (r % 5),
                     "time integration/b": 15.0, "time integration/a/c": 9.0}[path]
            if r == 7 and path == "time integration/a":
                total = 55.0                      # compute 70 s
            raw.extend([total, 0.01])
    lines.append(f"END {len(paths)}")
    (tmp_path / "rt.txt").write_text("\n".join(lines) + "\n")
    if sys.byteorder == "little":
        raw.byteswap()
    (tmp_path / "rt.bin").write_bytes(raw.tobytes())
    out = []
    diag_report.rank_timers_report(tmp_path / "rt", out.append)
    text = "\n".join(out)
    assert "7@c6n0000 (compute 70, outside 30)" in text
    assert "No rank spends less than 30 s (30% of the integration)" in text
    assert "typical rank's other 30 s" in text      # median compute ~40.2 -> outside ~59.8

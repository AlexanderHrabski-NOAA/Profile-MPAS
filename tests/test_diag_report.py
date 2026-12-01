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
    probe_file(d / "probe.post.txt")
    for n in range(4):
        monitor_file(d / "monitor" / f"c6n{n:04d}.log")
    suspects, text = run(tmp_path)
    assert not suspects and "suspects: none" in text


def test_slow_node_found_by_probe_and_clock(tmp_path):
    d = tmp_path / "diag"
    (d / "monitor").mkdir(parents=True)
    probe_file(d / "probe.pre.txt", slow_node="c6n0002")
    probe_file(d / "probe.post.txt")                      # recovered by the end
    for n in range(4):
        monitor_file(d / "monitor" / f"c6n{n:04d}.log", mhz=1500 if n == 2 else 2800)
    suspects, text = run(tmp_path)
    assert set(suspects) == {"c6n0002"}
    assert suspects["c6n0002"] == ["probe.pre", "monitor"]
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
    assert not suspects and "probe pre: missing" in text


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

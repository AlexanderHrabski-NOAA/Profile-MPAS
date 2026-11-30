#!/usr/bin/env python3
"""Summarize the node diagnostics of runs made with `diagnostics: true`.

    ./diag-report.py runs/<study>/experiments/<experiment> [...]

Reads <experiment>/diag/: probe.pre.txt and probe.post.txt (per-rank results of
config/diag/node-probe.c, run before and after MPAS), monitor/<host>.log (samples taken
beside MPAS by config/diag/node-monitor.sh), and rank_timers.txt/.bin (every rank's total and
slowest call in each MPAS timer, written by the patched MPAS). Prints the nodes that stand
out, and why.
Needs only the standard library.
"""

import argparse
import statistics
import sys
from array import array
from collections import defaultdict
from pathlib import Path

# A rank is slow when its fixed work takes this much longer than the median rank's (or its
# memory bandwidth falls this far below it).
SLOW_FACTOR = 1.15
BW_FACTOR = 0.85
# A node's clock is low when below this fraction of the median node's.
FREQ_FACTOR = 0.90
# Processes that are expected to be busy beside MPAS, or that the monitor itself runs.
IGNORED = {"srun", "slurmstepd", "slurmd"}
BUSY_PCPU = 20.0
# Per-rank timers (diag/rank_timers.*): a rank is slow in a timer when its total exceeds this
# multiple of the median rank's. Timers whose median rank spends less than MIN_TIMER_S in them
# are noise. A rank is "consistently slow" when it is slow in at least CONSISTENT_MIN timers
# and in CONSISTENT_FRAC of the eligible ones: one slow timer is ordinary load imbalance, many
# at once is a rank (or its node) that runs slowly whatever it is doing.
RANK_SLOW = 1.5
MIN_TIMER_S = 1.0
CONSISTENT_MIN = 3
CONSISTENT_FRAC = 0.25


def read_probe(path):
    """[(host, rank, cpu, naff, spin_med, spin_max, triad_med, triad_min, mhz)]"""
    rows = []
    for line in Path(path).read_text().splitlines():
        f = line.split()
        if len(f) != 9:
            continue
        try:
            rows.append((f[0], *(int(x) for x in f[1:4]), *(float(x) for x in f[4:])))
        except ValueError:
            continue
    return rows


def med(values):
    return statistics.median(values) if values else float("nan")


def probe_report(label, rows, out):
    out(f"\n== probe {label}: {len(rows)} ranks on {len({r[0] for r in rows})} nodes")
    spin_ref = med([r[4] for r in rows])
    bw_ref = med([r[6] for r in rows])
    out(f"   median rank: spin {spin_ref:.3f} s, triad {bw_ref:.2f} GB/s")
    slowest = max(rows, key=lambda r: r[4])
    out(f"   spread: spin max/median {slowest[4] / spin_ref:.2f} ({slowest[0]} rank {slowest[1]}), "
        f"triad min/median {min(r[6] for r in rows) / bw_ref:.2f}")

    by_node = defaultdict(list)
    for r in rows:
        by_node[r[0]].append(r)
    flagged = []
    for host, rs in sorted(by_node.items()):
        slow = [r for r in rs if r[4] > SLOW_FACTOR * spin_ref or r[6] < BW_FACTOR * bw_ref]
        shared = len(rs) - len({r[2] for r in rs})       # ranks that landed on a used CPU
        wide = sum(1 for r in rs if r[3] != 1)           # ranks allowed on more than 1 CPU
        if slow or shared:
            flagged.append((host, rs, slow, shared, wide))
    if not flagged:
        out("   no node stands out")
        return set()
    flagged.sort(key=lambda t: -max(r[4] for r in t[1]))
    out(f"   {len(flagged)} node(s) stand out (spin > {SLOW_FACTOR}x or triad < {BW_FACTOR}x median, "
        "or ranks sharing a CPU):")
    out("   node         slow/ranks  spin med/max (s)   triad med/min (GB/s)  MHz   shared-CPU  multi-CPU")
    for host, rs, slow, shared, wide in flagged[:15]:
        out(f"   {host:<12} {len(slow):>4}/{len(rs):<5}  {med([r[4] for r in rs]):6.3f}/{max(r[5] for r in rs):6.3f}"
            f"     {med([r[6] for r in rs]):6.2f}/{min(r[7] for r in rs):6.2f}"
            f"       {med([r[8] for r in rs]):5.0f}  {shared:>6}      {wide:>5}")
    return {t[0] for t in flagged}


def read_monitor(path):
    """[(epoch, load1, memavail_kB, mhz, n_D, psi, top)] ; top is a list of (pcpu, name)."""
    samples = []
    for line in Path(path).read_text().splitlines():
        f = line.split("\t")
        if len(f) < 6:
            continue
        try:
            top = []
            for tok in (f[6].split() if len(f) > 6 else []):
                pcpu, _, name = tok.partition(":")
                top.append((float(pcpu), name))
            psi = float(f[5]) if f[5] != "NA" else 0.0
            samples.append((int(f[0]), float(f[1]), int(f[2]), float(f[3]), int(f[4]), psi, top))
        except ValueError:
            continue
    return samples


def monitor_report(directory, out):
    logs = sorted(Path(directory).glob("*.log"))
    data = {p.stem: read_monitor(p) for p in logs}
    data = {h: s for h, s in data.items() if s}
    if not data:
        out("\n== monitor: no samples")
        return set()
    out(f"\n== monitor: {len(data)} nodes, {max(len(s) for s in data.values())} samples each")
    mhz = {h: med([s[3] for s in ss]) for h, ss in data.items()}
    ref = med(list(mhz.values()))
    flagged = set()
    rows = []
    for h, ss in sorted(data.items()):
        busy = defaultdict(int)
        for s in ss:
            for pcpu, name in s[6]:
                if pcpu >= BUSY_PCPU and name not in IGNORED:
                    busy[name] += 1
        reasons = []
        if ref > 0 and mhz[h] < FREQ_FACTOR * ref:
            reasons.append(f"clock {mhz[h]:.0f} MHz vs median {ref:.0f}")
        if busy:
            reasons.append("busy: " + ", ".join(f"{n} ({c} samples)" for n, c in sorted(busy.items())))
        if max(s[4] for s in ss) >= 5:
            reasons.append(f"{max(s[4] for s in ss)} processes in uninterruptible I/O (D state)")
        if reasons:
            flagged.add(h)
            rows.append(f"   {h:<12} " + "; ".join(reasons))
    lows = sorted(data, key=lambda h: min(s[2] for s in data[h]))[:3]
    out(f"   median clock {ref:.0f} MHz; lowest free memory: "
        + ", ".join(f"{h} {min(s[2] for s in data[h]) / 1e6:.0f} GB" for h in lows))
    out("\n".join(rows) if rows else "   no node stands out")
    return flagged


def read_rank_timers(prefix):
    """Read <prefix>.txt and <prefix>.bin written by MPAS with MPAS_RANK_TIMERS set.

    Returns (hosts, timers, data): hosts[rank], timers = [(calls, path)], and data[t] an
    array('d') of 2*nranks values, (total_s, slowest_call_s) per rank, for timer t.
    """
    prefix = str(prefix)
    hosts, timers, end = {}, [], None
    nranks = None
    for line in Path(prefix + ".txt").read_text().splitlines():
        f = line.split(None, 3)
        if not f or f[0].startswith("#"):
            continue
        if f[0] == "nranks":
            nranks = int(f[1])
        elif f[0] == "H":
            hosts[int(f[1])] = f[2]
        elif f[0] == "T":
            timers.append((int(f[2]), f[3]))
        elif f[0] == "END":
            end = int(f[1])
    if nranks is None or end is None:
        raise ValueError(f"{prefix}.txt is incomplete (the run did not reach the end of its timers)")
    if end != len(timers):
        raise ValueError(f"{prefix}.txt lists {len(timers)} timers but ends with END {end}")
    raw = array("d")
    with open(prefix + ".bin", "rb") as fh:
        raw.frombytes(fh.read())
    if len(raw) != len(timers) * nranks * 2:
        raise ValueError(f"{prefix}.bin has {len(raw)} values; expected "
                         f"{len(timers)} timers x {nranks} ranks x 2")
    stride = nranks * 2
    data = [raw[t * stride:(t + 1) * stride] for t in range(len(timers))]
    return [hosts.get(r, "?") for r in range(nranks)], timers, data


def rank_timer_analysis(hosts, timers, data):
    """Per-timer extremes and the ranks that are slow in many timers.

    Returns (rows, consistent): rows = [dict per eligible timer], consistent = {rank: [ratios]}
    where ratios are the rank's total over the median rank's, in the timers it is slow in.
    """
    nranks = len(hosts)
    rows, slow_in = [], defaultdict(list)
    for (calls, path), d in zip(timers, data):
        totals = d[0::2]
        med_ = statistics.median(totals)
        if med_ < MIN_TIMER_S or path == "total time":
            continue
        order = sorted(range(nranks), key=totals.__getitem__)
        slow = [r for r in range(nranks) if totals[r] > RANK_SLOW * med_]
        worst_call = max(range(nranks), key=lambda r: d[2 * r + 1])
        rows.append({"path": path, "median": med_, "max": totals[order[-1]], "min": totals[order[0]],
                     "slowest": order[-1:-4:-1], "fastest": order[:3], "totals": totals,
                     "n_slow": len(slow), "slow_hosts": len({hosts[r] for r in slow}),
                     "call_rank": worst_call, "call_s": d[2 * worst_call + 1]})
        for r in slow:
            slow_in[r].append(totals[r] / med_)
    need = max(CONSISTENT_MIN, int(CONSISTENT_FRAC * len(rows) + 0.999))
    consistent = {r: v for r, v in slow_in.items() if len(v) >= need}
    return rows, consistent, need


def rank_timers_report(prefix, out):
    try:
        hosts, timers, data = read_rank_timers(prefix)
    except (OSError, ValueError) as e:
        out(f"\n== per-rank timers: {e}")
        return set()
    rows, consistent, need = rank_timer_analysis(hosts, timers, data)
    out(f"\n== per-rank timers: {len(hosts)} ranks, {len(timers)} timers, {len(rows)} with a median "
        f"rank above {MIN_TIMER_S:g} s")
    rows.sort(key=lambda r: r["max"] - r["median"], reverse=True)
    out(f"   largest max - median first (slow = over {RANK_SLOW:g}x the median rank)")
    out("   timer                                            median s  max/med  slow ranks (nodes)  slowest (rank@host)")
    for r in rows[:12]:
        top = ", ".join(f"{k}@{hosts[k]}" for k in r["slowest"][:2])
        out(f"   {r['path'][-48:]:<48} {r['median']:9.1f}  {r['max'] / r['median']:7.2f}  "
            f"{r['n_slow']:>10} ({r['slow_hosts']:>3})      {top}")
    if not consistent:
        out(f"   no rank is slow in {need} or more timers")
        return set()
    by_host = defaultdict(list)
    for rank, ratios in consistent.items():
        by_host[hosts[rank]].append(rank)
    out(f"\n   {len(consistent)} rank(s) slow in at least {need} of {len(rows)} timers, on "
        f"{len(by_host)} node(s):")
    out("   node         ranks (slow in n timers, mean ratio to median rank)")
    for host, ranks in sorted(by_host.items(), key=lambda kv: -len(kv[1]))[:12]:
        shown = ", ".join(f"{r} ({len(consistent[r])}, {statistics.mean(consistent[r]):.1f}x)"
                          for r in sorted(ranks)[:4])
        out(f"   {host:<12} {len(ranks)} rank(s): {shown}" + (" ..." if len(ranks) > 4 else ""))
    return set(by_host)


def report(exp_dir, out=print):
    diag = Path(exp_dir) / "diag" if (Path(exp_dir) / "diag").is_dir() else Path(exp_dir)
    out(f"### {diag}")
    nodes = diag / "nodes.txt"
    if nodes.exists():
        out(f"   {len(nodes.read_text().split())} nodes in the allocation")
    suspects = defaultdict(list)
    for label in ("pre", "post"):
        p = diag / f"probe.{label}.txt"
        if p.exists() and p.stat().st_size:
            for h in probe_report(label, read_probe(p), out):
                suspects[h].append(f"probe.{label}")
        else:
            out(f"\n== probe {label}: missing or empty")
    if (diag / "monitor").is_dir():
        for h in monitor_report(diag / "monitor", out):
            suspects[h].append("monitor")
    if (diag / "rank_timers.txt").exists():
        for h in rank_timers_report(diag / "rank_timers", out):
            suspects[h].append("rank-timers")
    else:
        out("\n== per-rank timers: none (needs the patched MPAS build that 'diagnostics: true' makes)")
    out("\n== suspects: " + (", ".join(f"{h} ({'+'.join(w)})" for h, w in sorted(suspects.items()))
                             or "none"))
    return suspects


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("experiments", nargs="+", help="experiment directories (or their diag/ directory)")
    args = ap.parse_args(argv)
    for e in args.experiments:
        report(e)
    return 0


if __name__ == "__main__":
    sys.exit(main())

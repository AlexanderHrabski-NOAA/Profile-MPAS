"""Stage, submit and read the standalone communication probe (config/commprobe/comm-probe.c).

    ./comm-probe.py submit --machine gaeac6 --account ACCT --nodes 128 176 256
    ./comm-probe.py report runs/comm-probe/*

The probe is not an MPAS run: it times MPI communication at a given scale with every rank doing
identical work and no model code, so nothing in it can be load imbalance. Comparing node counts,
or the same node count under different libfabric/MPI settings (`--label`, `--env`, `--unset`),
shows whether communication itself changes with scale.
"""

import argparse
import re
import shutil
import statistics
import sys
from pathlib import Path

from . import REPO, SetupError, experiment, render
from .config import load_machines

PROBE_DIR = REPO / "config" / "commprobe"
RUNS = REPO / "runs" / "comm-probe"
WALLTIME = "00:20:00"

RESULT = re.compile(r"^RESULT (.*)$")


def parse_env(items):
    out = {}
    for item in items or []:
        key, sep, value = item.partition("=")
        if not sep or not key:
            raise SetupError(f"--env wants NAME=VALUE (got '{item}').")
        out[key] = value
    return out


def final_env(machine, overrides, unset):
    """The machine's own `env` (config/machines.yaml), then --env overrides, minus --unset."""
    env = dict(machine.env)
    env.update(overrides)
    for key in unset or []:
        env.pop(key, None)
    return tuple(env.items())


def stage(machine_key, nodes, tasks_per_node, label, account, qos, walltime, overrides, unset,
          overwrite=False, check_fs=True, root=None):
    machines = load_machines()
    if machine_key not in machines:
        raise SetupError(f"unknown machine '{machine_key}' (known: {', '.join(machines)}).")
    machine = machines[machine_key]
    account = account or machine.account
    if not account:
        raise SetupError(f"--account is required on machine '{machine.key}' (it has no default).")
    if tasks_per_node < 8:
        raise SetupError("--tasks-per-node must be at least 8 (the probe pairs ranks within a node).")
    root = Path(root) if root else RUNS
    edir = root / label / f"n{nodes}x{tasks_per_node}"
    if check_fs:
        experiment.check_compute_fs(machine, [edir])
    if edir.exists():
        if not overwrite:
            raise SetupError(f"{edir} already exists. Use -o to replace it, or another --label.")
        shutil.rmtree(edir)
    (edir / "modulefiles" / "mpas").mkdir(parents=True)
    (edir / "modulefiles" / "mpas" / f"{machine.module}.lua").write_text(
        render.modulefile(False, machine.key))
    shutil.copy(REPO / "utils" / "module-setup.sh", edir)
    shutil.copy(PROBE_DIR / "comm-probe.c", edir)
    name = f"commprobe-{label}-n{nodes}"
    (edir / "job.probe").write_text(render.comm_probe_job(
        machine.key, name, account, qos or machine.qos, nodes, tasks_per_node, walltime,
        final_env(machine, overrides, unset)))
    return edir


def read_results(path):
    """{(test, bytes): {key: value}} from a probe.out, in the order the tests ran."""
    results = {}
    for line in Path(path).read_text().splitlines():
        m = RESULT.match(line)
        if not m:
            continue
        fields = dict(tok.split("=", 1) for tok in m.group(1).split())
        results[(fields["test"], int(fields["bytes"]))] = fields
    return results


def run_dirs(paths):
    """The experiment directories (holding probe.out) under the given paths, in order."""
    found = []
    for p in map(Path, paths):
        if (p / "probe.out").exists():
            found.append(p)
        else:
            found += sorted(d for d in p.glob("*") if (d / "probe.out").exists())
    return found


def size_label(nbytes):
    for unit, div in (("MB", 1 << 20), ("KB", 1 << 10)):
        if nbytes >= div and nbytes % div == 0:
            return f"{nbytes // div} {unit}"
    return f"{nbytes} B"


def report(paths, out=print):
    dirs = run_dirs(paths)
    runs = []
    for d in dirs:
        try:
            runs.append((f"{d.parent.name}/{d.name}", read_results(d / "probe.out"), d))
        except (OSError, KeyError, ValueError) as e:
            out(f"{d}: cannot read probe.out ({e})")
    if not runs:
        out("No results found. A finished run has probe.out in its directory.")
        return 1
    tests = []
    for _, res, _ in runs:
        for key in res:
            if key not in tests:
                tests.append(key)
    width = max(len(label) for label, _, _ in runs) + 2
    out("time per iteration, microseconds: median over ranks (max over ranks)\n")
    out(f"{'test':<26}" + "".join(f"{label:>{max(width, 22)}}" for label, _, _ in runs))
    for key in tests:
        row = f"{key[0] + ' ' + size_label(key[1]) if key[1] else key[0]:<26}"
        for _, res, _ in runs:
            r = res.get(key)
            row += f"{'-':>{max(width, 22)}}" if r is None else \
                f"{float(r['median']):>10.1f} ({float(r['max']):>9.1f})".rjust(max(width, 22))
        out(row)
    bad = [(label, k, r["errors"]) for label, res, _ in runs for k, r in res.items() if r["errors"] != "0"]
    if bad:
        out("\nMESSAGES ARRIVED WRONG: " + "; ".join(f"{b[0]} {b[1][0]} {b[2]} errors" for b in bad))
    out("\nslowest rank on each run's largest halo exchange:")
    for label, res, _ in runs:
        halo = [r for k, r in res.items() if k[0] == "exch_halo"]
        if halo:
            r = max(halo, key=lambda x: float(x["max"]))
            out(f"  {label}: {r['slowest']} ({float(r['max']):.0f} us, median {float(r['median']):.0f})")
    for label, res, d in runs:
        env = d / "env.txt"
        if env.exists():
            fi = sorted(line for line in env.read_text().splitlines() if line.startswith(("FI_", "MPICH_")))
            out(f"  {label} settings: " + (" ".join(fi) if fi else "(none of FI_/MPICH_)"))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(prog="comm-probe.py", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)

    s = sub.add_parser("submit", help="stage and submit the probe at one or more node counts")
    s.add_argument("--machine", default="gaeac6")
    s.add_argument("--account")
    s.add_argument("--qos")
    s.add_argument("--nodes", type=int, nargs="+", required=True)
    s.add_argument("--tasks-per-node", type=int, default=192)
    s.add_argument("--label", default="default", help="names the settings under test (a directory)")
    s.add_argument("--env", action="append", metavar="NAME=VALUE",
                   help="set a variable in the job (replaces the machine's value)")
    s.add_argument("--unset", action="append", metavar="NAME",
                   help="leave one of the machine's variables (config/machines.yaml) out")
    s.add_argument("--walltime", default=WALLTIME)
    s.add_argument("--no-submit", action="store_true", help="stage the directories only")
    s.add_argument("-o", "--overwrite", action="store_true")

    r = sub.add_parser("report", help="compare finished runs")
    r.add_argument("paths", nargs="+", help="run directories, or directories holding them")

    args = ap.parse_args(argv)
    try:
        if args.command == "report":
            return report(args.paths)
        overrides = parse_env(args.env)
        for nodes in args.nodes:
            edir = stage(args.machine, nodes, args.tasks_per_node, args.label, args.account,
                         args.qos, args.walltime, overrides, args.unset, args.overwrite)
            if args.no_submit:
                print(f"{edir}: staged")
            else:
                print(f"{edir}: job {experiment.submit(edir, 'job.probe')}")
        return 0
    except SetupError as e:
        sys.exit(f"Error: {e}")

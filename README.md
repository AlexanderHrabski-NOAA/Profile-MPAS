# Profile MPAS: Build, Partition, and Run Scaling Studies

## Overview

This repository sets up, builds, and submits MPAS-Atmosphere experiments on Ursa or Gaea C6 (see [Machines](#machines)), either with Scalasca/Score-P profiling or as a plain `native` build that relies on MPAS's own timers. You describe a *study* in a single YAML file: which MPAS to use, which resolution, and how many nodes and ranks. One command then builds MPAS, generates any missing grid partitions, writes a run directory for every experiment in the study, and submits them. The main use case is a strong-scaling study, where the same case runs at 1, 2, 4, ... nodes, but nothing stops you from comparing MPAS versions or profiling modes in the same study. `plot-timing.py` then turns the logs of a finished run, or a whole study, into summary tables and figures (see [Looking at Timing](#looking-at-timing)).

Each experiment directory records exactly what produced it (the MPAS commit, this repository's commit, the rendered job card, the `gpmetis` command), so a result can be reproduced later.

## Setup

Begin by cloning this repository to the location you would like to keep your studies, and entering it:

```bash
git clone https://github.com/AlexanderHrabski-NOAA/Profile-MPAS.git
cd Profile-MPAS
```

### Python dependencies

The driver is `build-and-run.py`. It needs Python 3.8 or newer with PyYAML and Jinja2:

```bash
pip install --user -r requirements.txt
```

If you would rather keep these out of your user site, create a virtual environment first. Either way, the driver runs on the login node and does not need the compiler modules loaded; it loads them itself when it builds.

### MPAS source

MPAS lives in the `MPAS-Model` submodule. Initialize it with:

```bash
git submodule update --init
```

Only the top-level submodule is needed here; the driver initializes MPAS's own nested submodules in each build clone. The commit the submodule is pinned to is what a study builds unless you ask for something else. Note that the build step works on a clone of this directory, never on the submodule itself, so you can leave it alone. If the submodule can't be cloned, or you would like to build from a different repository, you can point a study at any MPAS clone with `mpas: {repo: /path/to/MPAS-Model}` (see below).

### METIS

MPAS decomposes the grid with a METIS partition file, and one is needed for every rank count you run. When a partition is missing, the driver generates it with `gpmetis`. Build METIS once with the Intel compilers loaded:

```bash
# with the Intel oneAPI compilers (icx) available, e.g. after `module use`/`module load` of your usual stack
./utils/build-metis.sh
```

This installs `gpmetis` into `utils/METIS/install/bin`, which the driver looks for first. A `gpmetis` already on your `PATH` also works.

### Data directories

The grids, ICs, and fix files are large and live outside the repository. Create (or symlink) three directories at the top level of the repository, each with one subdirectory per resolution:

```
ic/60km/          initial conditions and static files:
                    global.60km.init.nc, global.60km.ugwp_oro_data.nc, ...
fix/60km/         everything else MPAS reads at runtime (RRTMG data, lookup tables, ...)
partition/60km/   global.60km.graph.info, plus the generated
                    global.60km.graph.info.part.<nranks> files
```

Every file in `ic/<res>/` and `fix/<res>/` is symlinked into each experiment directory for that resolution. From `partition/<res>/`, only the partition file for that experiment's rank count is linked. The `ic`, `fix`, and `partition` directories are ignored by git, so symlinking them to the shared locations is fine.

### Resolutions

A resolution is a name that selects a grid. They are defined in `config/resolutions.yaml`:

```yaml
60km:
  stem: global.60km     # prefix of the grid files
  mesh: x1.40962        # mesh id in the surface-update file name
  dt: 300.0             # config_dt
```

To add one, add an entry here and create `ic/<name>/`, `fix/<name>/`, and `partition/<name>/`. The stem determines the file names, so the init file must be `<stem>.init.nc` and the graph file `<stem>.graph.info`.

## The Setup YAML

A study is a YAML file with a name, a block of defaults, and a list of experiments. This is `studies/strong-scaling-60km.yaml`:

```yaml
study: strong-scaling-60km

defaults:
  resolution: 60km
  tasks_per_node: 96
  profile: scalasca
  walltime: "00:40:00"

experiments:
  - sweep:
      nodes: [1, 2, 4, 8, 16]
```

Each entry in `experiments` is laid over `defaults` to make an experiment. An entry with a `sweep` expands into one experiment per combination of the listed values (a cartesian product), so the file above makes five experiments. You can mix sweeps and single experiments freely, for example to add a `native` baseline with no instrumentation overhead:

```yaml
experiments:
  - sweep: {nodes: [1, 2, 4, 8]}
  - {name: baseline_native, nodes: 4, profile: native}
```

Sweep keys can reach into `mpas` with a dotted name, which is how you compare MPAS versions: `sweep: {mpas.ref: [MPAS-v8.4.2-1.19, develop], nodes: [4, 8]}`.

To vary parameters together instead of crossing them, use `zip`. Its lists are matched by position, so they must all be the same length, and each key can appear in only one of `sweep` and `zip`:

```yaml
experiments:
  - zip:
      nodes: [1, 2, 4]
      pio.iotasks_per_node: [1, 2, 4]   # 3 experiments: (1, 1), (2, 2), (4, 4)
```

An entry can have both. The zipped pairs are then crossed with the `sweep`, so adding `sweep: {output: [true, false]}` to the entry above makes 2 x 3 = 6 experiments. Dotted keys work in `zip` just as they do in `sweep`.

### Keys

| Key | Default | Meaning |
|---|---|---|
| `machine` | `ursa` | A key from `config/machines.yaml`: `ursa` or `gaeac6`. Selects the modules, Slurm directives, and MPI settings. See [Machines](#machines). |
| `resolution` | (required) | A key from `config/resolutions.yaml`. |
| `nodes` | (required) | Number of nodes. |
| `tasks_per_node` | | MPI ranks per node. Total ranks = `nodes * tasks_per_node`. |
| `ntasks` | | Total MPI ranks instead. Give exactly one of `tasks_per_node` or `ntasks`. |
| `cpus_per_task` | `1` | Threads per rank. |
| `profile` | `scalasca` | `scalasca`: build with the Score-P compiler wrappers and run under `scalasca --analyze`. `native`: a plain build and run; timing comes from MPAS's own timers. The old `true` and `false` still work and mean `scalasca` and `native`. |
| `mpas.ref` | submodule pin | Branch, tag, or commit hash of MPAS to build. |
| `mpas.repo` | the `MPAS-Model` submodule | Path or URL of a different MPAS repository. |
| `walltime` | `00:40:00` | Slurm time limit. |
| `account`, `qos` | from the machine (`fv3-cpu`, `batch` on Ursa; none, `normal` on Gaea C6) | Slurm account and QOS. Gaea C6 has no default account, so a study there must set `account`. |
| `start_time`, `run_duration` | `2026-1-26_00:00:00`, `7_00:00:00` | Written to `config_start_time` and `config_run_duration`. |
| `output` | `true` | `false` turns off all model output: restart, history, and diagnostics get `output_interval="none"`. Input streams are untouched. |
| `diagnostics` | `false` | `true` adds node diagnostics around the run: a per-rank probe before MPAS, a monitor beside it, per-rank timers, and Cray MPICH / CXI reporting. Needs `profile: native`. Adds `_diag` to the generated name. See [Node diagnostics](#node-diagnostics). |
| `pio.num_iotasks` | `0` | `config_pio_num_iotasks`: how many ranks do file I/O. `0` means every rank does. |
| `pio.stride` | `1` | `config_pio_stride`: rank spacing between I/O ranks. Needs `num_iotasks * stride <= ranks`. |
| `pio.iotasks_per_node` | | Instead of the two above: put this many I/O ranks on every node. Sets `num_iotasks = nodes * k` and `stride = ranks_per_node // k`, so with 96 ranks per node `iotasks_per_node: 2` gives stride 48. `0` means every rank does I/O (same as the defaults above), which is handy as the baseline in a sweep. Cannot be combined with `num_iotasks` or `stride`. With `ntasks`, it must divide evenly across nodes. |
| `pio.io_type` | MPAS default (`pnetcdf`) | One of `pnetcdf`, `pnetcdf,cdf5`, `netcdf`, `netcdf4`. Written as the `io_type` attribute on the restart, history, and diagnostics streams only; PIO must have been built with support for it. |
| `name` | generated | Experiment directory name. |

Unknown keys are an error, so a typo fails immediately instead of being silently ignored. The generated name looks like `60km_MPAS-v8.4.2-1.19_prof_n4x96`: resolution, MPAS ref, `prof` (for `scalasca`) or `native`, then nodes and ranks per node (or `n4t384` for nodes and total tasks). Non-default I/O settings add a suffix (`_noout`, `_io2pn` for `iotasks_per_node`, `_io8s48` for `num_iotasks`/`stride`, then the `io_type`), so sweeping them gives distinct names. A machine other than Ursa adds its key as the last suffix (`_gaeac6`). Names must be unique within a study.

`pio` and `mpas` are nested, so sweeps reach into them with dotted keys, for example `sweep: {nodes: [1, 2, 4], pio.iotasks_per_node: [1, 2], output: [true, false]}`. `studies/io-scaling-60km.yaml` is a worked example. The MPAS documentation suggests one or two I/O ranks per node as a starting point.

Note that `profile` is a property of the experiment, not of MPAS. It changes how MPAS is built (the compiler wrappers in the modulefile) and how it is launched, but not which source is used. MPAS's own timers are compiled into every build, so every run, `scalasca` or `native`, writes its timing to `log.atmosphere.0000.out`. Scalasca runs just carry the instrumentation overhead, so use `native` when you want clean timings, such as for a scaling study.

## Machines

`config/machines.yaml` describes each machine a study can target with `machine:`: the MPAS modulefile name, how to get a `module` command in a bare shell, which MPI it uses, default Slurm account and QOS, extra `#SBATCH` lines and `srun` arguments, which file system the compute nodes mount, and where Scalasca lives. Ursa is the default, so existing studies are unchanged.

**Gaea C6** (`machine: gaeac6`). These follow the [RDHPCS Gaea documentation](https://docs.rdhpcs.noaa.gov/systems/gaea_user_guide.html):

- **Where to run.** Run the driver on a C6 login node (`gaea61` to `gaea66`). The build happens there, and MPAS's `build.sh` picks `mpas/gaeac6.intel` from the host name.
- **Put everything on F6.** C6 compute nodes mount only `/gpfs/f6`, so not `/ncrc/home` and not F5. Clone this repository under `/gpfs/f6/<project>/scratch/<user>/` and keep the `ic/`, `fix/`, and `partition/` data there. The driver checks this (after following symlinks) and refuses to build or stage otherwise, naming the offending paths.
- **Modules.** The modulefile is `templates/gaeac6.intel.lua.j2`, which follows MPAS's own `modulefiles/mpas/gaeac6.intel.lua` (spack-stack 2.0.0 with oneAPI 2025.2.1, the same compiler version as Ursa, and Cray MPICH 8.1.32; the compilers live in the system oneAPI under `/opt/intel/oneapi`). Unlike upstream's it does not load MKL, as on Ursa. Per the RDHPCS docs, the job card initializes modules from `$MODULESHOME` rather than using a login shell.
- **Compilers.** `ifx`, `icx`, and `icpx` only. The modulefile sets `MPICH_FC`, `MPICH_CC`, and `MPICH_CXX` (Cray MPICH's counterpart of Intel MPI's `I_MPI_*` on Ursa) so `mpifort`, `mpicc`, and `mpic++` call them. Before compiling, the driver checks each wrapper with `-show` and `--version` and stops with an error if one calls anything else (`wrapper_compilers` in `config/machines.yaml`). If that check trips on a real C6 login node, `mpifort -show` shows what the wrapper really does.
- **Slurm.** Jobs are submitted with `--clusters=c6 --partition=batch` (1 to 512 nodes, 16 h maximum) and QOS `normal`, the default. Use `qos: debug` for short jobs (1 h maximum). There is no default account, so set `account` in the study.
- **Ranks per node.** C6 nodes have 192 cores (2 x 96-core EPYC), each with two hardware threads. Use `tasks_per_node: 192` for fully packed nodes; the driver does not check this. `srun` gets `--hint=nomultithread --cpu-bind=cores`, so ranks land on distinct physical cores rather than on sibling hardware threads. The job card sets no Intel MPI variables (`I_MPI_*`), since C6 uses Cray MPICH. It does export two Slingshot (CXI) libfabric settings, listed under `env:` for `gaeac6` in `config/machines.yaml`: `FI_CXI_RX_MATCH_MODE=hybrid` (without it, very large runs can die with `LE resources not recovered during flow control`) and `FI_CXI_OFLOW_BUF_SIZE=52428800`, 50 MB overflow buffers instead of the 12 MB default (for `OVERFLOW buffer list exhausted`). Edit or add entries there to tune them; any machine can use `env:`.
- **Profiling.** `profile: scalasca` is refused on C6 because no Scalasca/Score-P install is configured (the RDHPCS documentation does not describe one). Use `profile: native`, which is the better choice for scaling timings anyway. If you have a Scalasca built against Cray MPICH, add its `modulepath` and `module` under `scalasca:` for `gaeac6` in `config/machines.yaml`, and `profile: scalasca` then builds with the `scorep-` wrappers.
- `studies/strong-scaling-10km-gaeac6.yaml` is a starting point.

To add another machine, add an entry to `config/machines.yaml`, a `templates/<module>.lua.j2` modulefile template, and a branch for it in `utils/module-setup.sh`.

## Running a Study

Always start with a dry run. It validates the YAML, resolves every MPAS ref to a commit, renders every template, and prints what would happen, without cloning, building, or submitting anything:

```bash
./build-and-run.py --dry-run studies/strong-scaling-60km.yaml
```

```
Experiments:
  name                               machine  res   nodes  ranks  tpn  mpas          profile
  60km_MPAS-v8.4.2-1.19_prof_n1x96   ursa     60km  1      96     96   a064c194c1a0  prof
  ...

Builds: 1
  a064c194c1a0-prof  [build]

Partitions:
  60km x 96: generate
  ...
```

The tool prints one row per experiment, how many builds it needs, and which partitions will be generated. Once that looks right, run it for real:

```bash
./build-and-run.py studies/strong-scaling-60km.yaml
```

The steps, in order:

1. **Validate.** Check the YAML, the resolutions, the data directories, and resolve each `mpas.ref` to a full commit hash. If a ref isn't in the source repository yet, the driver runs `git fetch` there and tries again.
2. **Build.** MPAS is cloned from the source repository and checked out at the resolved commit. Its nested submodules (the physics packages, such as MMM-physics, TEMPO, and UGWP) are then initialized at the commits MPAS pins, which needs network access to GitHub, and the model is built with `build.sh`. There is one build per unique *(commit, profile, machine)* triple, shared by every experiment that needs it, so a five-point scaling study builds once, and the same binary runs at every scale. A finished build is marked with a `.build-ok` file and reused on later runs.
3. **Partition.** For each rank count that doesn't have a `partition/<res>/<stem>.graph.info.part.<nranks>` file, the driver runs `gpmetis -minconn -contig -niter=200 <stem>.graph.info <nranks>`. A single-rank run needs no partition file and MPAS doesn't read one.
4. **Stage.** Each experiment directory is written and then submitted with `sbatch`.

Everything that can fail (validation, builds, partitions) happens before the first job is submitted, so a failed build leaves nothing half-submitted.

### Options

| Flag | Effect |
|---|---|
| `--dry-run` | Validate and print the plan. Changes nothing. |
| `--no-submit` | Build and stage, but don't call `sbatch`. Useful for looking at a job card before it goes in the queue. |
| `--rebuild` | Rebuild MPAS even when a finished build exists. |
| `-o`, `--overwrite` | Replace experiment directories that already exist. Without it the driver refuses to touch them. Builds are kept either way. |

## What You Get

Everything is created under `runs/<study>/`, which is ignored by git:

```
runs/strong-scaling-60km/
  study.yaml                    copy of the setup file used
  builds/a064c194c1a0-prof/     clone of MPAS at that commit, with build/ inside
  experiments/60km_MPAS-v8.4.2-1.19_prof_n4x96/
    job.fcst                    the batch script that was submitted
    namelist.atmosphere         rendered for this experiment
    streams.atmosphere
    stream_list.*               copied from config/mpas
    scorep.filt                 copied from config/scalasca (profiled runs only)
    modulefiles/mpas/ursa.intel.lua   (gaeac6.intel.lua on Gaea C6)
    module-setup.sh
    global.60km.init.nc  ...    symlinks to ic/ and fix/
    global.60km.graph.info.part.384   symlink to the partition
    provenance.yaml
    jobid
```

The job runs the binary inside the study's own `builds/` directory, not a shared build somewhere else, so rerunning an old experiment uses the executable it was built with.

### Reproducing an experiment

`provenance.yaml` records the resolved experiment settings, the MPAS commit and build location, the commit of this repository (and whether it had uncommitted changes), a hash of the modulefile, the `gpmetis` command if one was run, and the job ID. The clone in `builds/` keeps its `origin` pointing at the repository it was cloned from, so `git -C builds/<build> remote -v` and `git -C builds/<build> log -1` tell you where the source came from.

One thing to know: MPAS's `build.sh` reads the modulefile from inside its own tree, so the driver writes the rendered modulefile (`modulefiles/mpas/ursa.intel.lua`, or `gaeac6.intel.lua` on Gaea C6) into the clone before building. The clone's `git status` will therefore show that one file as changed (or added). This is expected.

## Node diagnostics

A run that is slow on only some ranks (one node with throttled clocks, a rank that lost its core binding, a daemon eating a core) shows up in MPAS's timers as poor parallel efficiency in kernels that do no communication, but the timers cannot say *which* node. Setting `diagnostics: true` on an experiment adds what is needed to tell:

- **Probe.** Before MPAS starts, the job builds `diag/node-probe.c` with `$CC` and runs it on every rank, with the same placement and binding as MPAS. Each rank does a fixed amount of CPU-bound work and a memory-bandwidth test (`triad`), in lockstep, and writes one line: host, rank, the core it ran on, how many CPUs it may use, its timings, and its core frequency under load. It lands in `diag/probe.pre.txt`. The probe takes a few seconds, plus the time `srun` needs to launch it.
- **Monitor.** `diag/node-monitor.sh` runs once per node beside MPAS (as a second `srun --overlap` step) and samples every 15 s: load, free memory, mean CPU clock, processes stuck in I/O, CPU pressure, and the busiest non-MPAS processes. One file per node in `diag/monitor/`. Set `INTERVAL` in the job card to change the period. It needs Slurm 20.11 or newer for `--overlap`; if the step cannot start, the run is unaffected and `diag/monitor.err` says why.
- **Per-rank timers.** MPAS's timer table only prints the minimum, maximum and average over ranks, so it can say that a kernel is imbalanced but not which rank is slow. With `diagnostics: true` the study builds MPAS with `config/diag/mpas-rank-timers.patch` applied (its own build, `<commit>-native-diag-<machine>`, with the patch's hash in `.build-ok`), and the job card sets `MPAS_RANK_TIMERS=diag/rank_timers`. When MPAS finishes it writes every rank's total time and slowest single call in every timer, with the rank's host, to `diag/rank_timers.txt` and `.bin` (the timer count × rank count × 16 bytes, about 25 MB for the 10 km case on 256 nodes). Like everything MPAS writes unformatted, the `.bin` file is big-endian (MPAS compiles with `-convert big_endian`); `diag-report.py` knows this. The patch only reads values the native timers already keep, and does nothing unless `MPAS_RANK_TIMERS` is set. It is written for `MPAS-v8.4.2-1.19`; on another ref the driver stops with the `git apply` error before anything is built.
- **MPI reporting.** For the MPAS step only, the job card also sets Cray MPICH and libfabric variables that report and do not change how MPI communicates: `MPICH_OFI_CXI_COUNTER_REPORT=3` with `MPICH_OFI_CXI_COUNTER_REPORT_FILE=diag/cxi/counters-` (the NIC counters at `MPI_Finalize`: a summary of min, mean and max over the NICs in the job's Slurm output, and files `diag/cxi/counters-.<host>`; in the first runs those files appeared only for the 3 hosts that had network timeouts, and not at all when there were none, so they are not a per-node dump. The format is HPE's and `diag-report.py` does not read it), `MPICH_ENV_DISPLAY` and `MPICH_VERSION_DISPLAY` (the MPI settings and version, in the job's Slurm output), `MPICH_MEMORY_REPORT=1` (the MPI memory high-water mark, also in the Slurm output). They are set after the probe, so the probe does not write into the same files. Which of these the installed Cray MPICH honors, and what its counter files hold, is documented in `man intro_mpi`; check there before relying on a value.
- **Context.** `diag/nodes.txt` (the allocation, one host per line), `diag/env.txt` (the `SLURM_`, `FI_`, `MPICH_`, `OMP_` environment MPAS ran with, including the MPI reporting settings) and `diag/job.txt` (`scontrol show job`).

`diag-report.py` reads these and lists the nodes that stand out, and why:

```bash
./diag-report.py runs/<study>/experiments/<experiment>
```

From the per-rank timers it lists the timers with the largest gap between the slowest and the median rank, with the slowest ranks and their hosts, and the ranks that are slow (over 1.5 times the median rank) in at least a quarter of the timers and at least three. One slow timer is ordinary load imbalance, but a rank that is slow in many unrelated kernels is a slow rank or a slow node, and its host is listed as a suspect.

A node is flagged by the probe and the monitor when a rank's fixed work takes more than 1.15 times the median rank's, its memory bandwidth is below 0.85 times the median, two ranks ran on the same CPU, its median clock is under 90% of the median node's, a non-MPAS process used more than 20% of a core, or five or more processes were stuck in uninterruptible I/O. A healthy run reports `suspects: none`. The thresholds are constants at the top of the script.

The probe costs about a minute of the allocation, so use `diagnostics` when investigating, not in every scaling run. The per-rank timers add nothing to the timed regions of the run, because they are written after `total time` has stopped: one small `MPI_Gather` per timer (32 timers in the 10 km case) and about 25 MB of output at 49152 ranks, at the very end. The monitor wakes once per sample on every node. `studies/repro-slow-ranks-10km-gaeac6.yaml` is a worked example. A probe that finds nothing does not clear the node: a fault that appears only after a long run, or only under MPAS's memory access pattern, would not show up in a few seconds.

## Communication probe

The timers in a model run cannot say how much of the time outside the compute kernels is communication and how much is waiting for slower ranks, because waiting happens inside the MPI calls. `comm-probe.py` times communication on its own: a small MPI program (`config/commprobe/comm-probe.c`) in which every rank does identical work, starts each measurement after a barrier, and runs no model code, so nothing it measures can be load imbalance. Run it at several node counts, or at one count under different settings, and compare.

```bash
./comm-probe.py submit --nodes 128 176 256 --account <project>     # one job per node count, label "default"
./comm-probe.py report runs/comm-probe/default
```

Run it on a login node of the machine it targets, from a clone under the compute file system, as for a study. `--machine` (default `gaeac6`), `--tasks-per-node` (192), `--walltime` (20 minutes) and `--qos` are the usual job settings; `--no-submit` only stages the directories (`runs/comm-probe/<label>/n<nodes>x<tasks>/`), and `-o` replaces one that exists. The job exports the machine's own `env` from `config/machines.yaml` (the CXI settings on Gaea C6). To test other settings give them a new `--label` and change the environment: `--env FI_CXI_RX_MATCH_MODE=software` sets or replaces a variable, `--unset FI_CXI_OFLOW_BUF_SIZE` leaves one out. Keep in mind that the machine's settings exist because large jobs fail without them, so a job without them may fail or hang until its walltime.

What it measures, as microseconds per iteration over ranks (the report prints the median and the maximum, and flags any message that arrived with the wrong contents):

| Test | What it is |
|---|---|
| `pingpong` 8 B, 1 MB | One rank on each pair of adjacent nodes, with nothing else running: the unloaded one-way latency and bandwidth between nodes. |
| `allreduce`, `barrier` | One `MPI_Allreduce` of a double, and `MPI_Barrier`, over all ranks. |
| `exch_near` | Every rank exchanges 8 KB messages with 6 ranks on its own node (intra-node only). |
| `exch_far` | Every rank exchanges with the same slot on the next and previous node (inter-node only), 8 KB and 64 KB. |
| `exch_halo` | Like a model halo exchange: post all receives, post all sends, wait. Six on-node partners, and two off-node ones for the 56 ranks on each node that sit at the edge of its patch of the grid. 8 KB, 64 KB, 256 KB. |

Reading the comparison: `exch_near` should not depend on the node count at all, so a change there points at the nodes and not the network. If `exch_far` and `exch_halo` are the same at 176 and 256 nodes, the network is not why communication costs more at 256, and the time is something else. If they rise with the node count, the MPI or network layer is, and the same run under other settings shows which. The probe gives times per exchange, not per model step: how many exchanges a step makes is not something it knows. It is also a rough stand-in for the model's traffic (real neighbors and message sizes depend on the grid), so use it to compare scales and settings, not to predict model time.

## Looking at Profiles

A profiled job writes a Score-P measurement directory (its name starts with `scorep_`) in the experiment directory. `sourceme.sh` loads the tools used to examine it (`cube`, `cubelib`, and Qt for the GUI). Source it, and then use Scalasca as usual:

```bash
source sourceme.sh
scalasca --examine <the scorep_ directory>
```

The `sourceme.sh` module path is specific to one user's scratch directory, so you will likely need to edit it for yours. Edit `config/scalasca/scorep.filt` to change what Score-P filters out of the measurement; it is copied into every profiled experiment when it is staged.

## Looking at Timing

MPAS times itself. Each step writes `Timing for integration step` to the log, each output write and the initial read write their own timing lines, and at shutdown rank 0's log gets a table of MPAS's timers (`time integration`, `physics driver`, individual schemes, and so on) reduced over all ranks. That is all in `log.atmosphere.0000.out` in the experiment directory, and nothing needs to be switched on.

`plot-timing.py` reads those logs. It takes a log file, an experiment directory, or a whole study directory (anything holding logs, found recursively), so you can copy `runs/<study>/experiments` to your own machine and run it there. It needs nothing from Ursa or Slurm. Experiment directories also carry `provenance.yaml`, which supplies the node count, resolution, and mode; a bare log works too, with those left blank.

```bash
./plot-timing.py runs/strong-scaling-60km                # interactive windows
./plot-timing.py runs/strong-scaling-60km --save out     # PNG figures plus two CSV files
./plot-timing.py runs/10km/experiments/10km_*_n64x96     # a single run
```

It always prints a table of the runs first (status, wall time, simulated days per day, mean step time, phase shares) and any caveats. By default it opens interactive windows, which needs a display; over ssh use `--save DIR`, which writes the figures and `results.csv` (one row per run) and `timers.csv` (every run's timer tree, one row per timer). Other flags: `--format png|pdf|svg`, `--no-csv`, and `--x nodes` to put nodes on the x axis of the study plots instead of ranks. The figures need `matplotlib` (`pip install -r requirements.txt`); the table and CSV files do not.

**One run** gets two figures. *Overview* shows the wall time of every step (with the periodic radiation steps and the step before each output marked), where the wall time goes (integration, output, setup), and how long each output write took. *Components* shows the largest timers under `time integration`, the physics schemes, and how much time each component loses to load imbalance.

**A study** (several runs) gets seven. *Scaling*, when the runs differ in rank count, shows total time, integration time, speedup, and parallel efficiency against perfect scaling. *Breakdown* has three panels: the phases and every component of `time integration`, each as a percentage of total run time, and every scheme of the `physics driver` as a percentage of the time spent in the physics driver. Every bar adds to 100%: time that the named parts do not cover appears as "other / untimed", "(own time)", or "outside ...", so shifts in where the time goes are easy to compare across runs and series. *Breakdown (seconds)* repeats the same three panels in absolute seconds, so bar heights show how the time itself changes: the first two panels each stack to the run's total time and the third to the physics driver's time (its components keep the same order and colors as the percentage version). Components past the eighth reuse the palette with a hatch pattern. *Imbalance* shows the time lost to load imbalance as a percentage of total run time (one line per series, so series are easy to tell apart; the sum over components of (1 − par_eff) × time, an upper bound because timers are maxima over ranks), next to the same loss split by component (the ten largest, stacked, adding up to the line). *Imbalance components* has one small panel per component, ordered by time lost: that component's own imbalance (1 − par_eff) against size, one line per series, on a shared scale. *Quality* shows the wall-clock minutes needed per forecast (simulated) day, where lower is faster, and cost in node-hours per simulated day. *Steps* shows histograms of step wall time divided by each run's median, one panel per size with the series overlaid: the main peak sits at 1× and the periodic radiation steps form a second peak, with a dashed line at the spike threshold. Runs that share a resolution, mode, and I/O settings form one scaling series; mixing modes or settings gives one line per series.

A few things worth knowing when you read the numbers:

- **The mean step time is total over steps, not the median.** Radiation runs every 30 model minutes and costs several times a normal step, so the median understates the real cost.
- **Timer values are maxima over ranks.** A timer's `total` is the slowest rank's time, so a parent's children can add up to slightly more than the parent, and the shares from the table are approximate. `par_eff` is the mean over the maximum, so `1 − par_eff` is the share of that timer's time spent waiting on the slowest rank.
- **Output time comes from the write lines, not the timer table.** The `stream_output` timer counts every check of the output alarm, not just the real writes.
- **A run that did not finish** is marked `incomplete` (or `error` if MPAS logged errors). It has its steps but no timer table, so it appears in the table and the step plots only.
- **Scalasca runs are slower** than native ones because of instrumentation. Compare like with like; the tool warns when a study mixes them.

## Customizing

The files in `templates/` are [Jinja2](https://jinja.palletsprojects.com/) templates, and they are the single source of truth for what gets written to an experiment:

- `job.fcst.j2`: the Slurm script. The `scalasca` and `native` versions are the same template; the Score-P environment and the `scalasca --analyze` launcher appear only in `scalasca` mode.
- `ursa.intel.lua.j2`, `gaeac6.intel.lua.j2`: the modulefile for each machine, used for both the build and the run. The `scalasca` version differs only in the `scorep-` prefix on the compiler wrappers (and, on C6, in loading Scalasca).
- `namelist.atmosphere.j2` and `streams.atmosphere.j2`: the MPAS namelist and streams. Only the values that depend on the resolution, the start time and duration, the partition prefix, and the `output` and `pio` settings are variables; everything else is as you would write it by hand.

Missing variables are an error rather than an empty string, so if you add `{{ something }}` to a template and forget to pass it, the dry run will tell you.

To add a new setup key, add it to `DEFAULTS` or `EXPERIMENT_KEYS` in `mpas_profile/config.py`, pass it through the matching function in `mpas_profile/render.py`, and use it in a template.

## Tests

```bash
python -m pytest tests
```

The tests for `plot-timing.py` draw real figures and are skipped when `matplotlib` is not installed. They run on a trimmed copy of a real log (`tests/data/`) and on synthetic logs written by `tests/logsynth.py`, which follow the same fixed-width format.

The unit tests cover the setup parsing and the templates. The end-to-end test runs a copy of the whole tool against a small fake MPAS repository, with stand-ins for `module`, `sbatch`, and `gpmetis`, so it needs no cluster. It checks that a sweep makes one build, the right partitions, and one submission per experiment, and that a failed build submits nothing. It does not replace running a real job on Ursa or Gaea C6.

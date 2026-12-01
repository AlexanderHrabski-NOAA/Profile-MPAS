"""Render the Jinja2 templates in templates/."""

from jinja2 import Environment, FileSystemLoader, StrictUndefined

from . import REPO
from .config import DEFAULT_MACHINE, load_machines

_env = Environment(
    loader=FileSystemLoader(str(REPO / "templates")),
    undefined=StrictUndefined,
    keep_trailing_newline=True,
    trim_blocks=True,
    lstrip_blocks=True,
)


def modulefile(profile, machine=DEFAULT_MACHINE):
    m = load_machines()[machine]
    return _env.get_template(f"{m.module}.lua.j2").render(
        profile=profile, scalasca=m.scalasca)


def job(exp, mpas_bin):
    m = load_machines()[exp.machine]
    return _env.get_template("job.fcst.j2").render(
        name=exp.name, tag=exp.tag, profile=exp.scorep, account=exp.account,
        qos=exp.qos, nodes=exp.nodes, tasks_per_node=exp.tasks_per_node,
        ntasks=exp.ntasks, cpus_per_task=exp.cpus_per_task,
        walltime=exp.walltime, mpas_bin=mpas_bin, machine=m.key,
        module=m.module, mpi=m.mpi, sbatch=m.sbatch,
        srun_args=" ".join(m.srun_args), env=m.env,
        diagnostics=exp.diagnostics)


def comm_probe_job(machine_key, name, account, qos, nodes, tasks_per_node, walltime, env):
    """Job card for the communication probe. `env` is the final ((name, value), ...) to export."""
    m = load_machines()[machine_key]
    return _env.get_template("job.comm-probe.j2").render(
        name=name, account=account, qos=qos, nodes=nodes, tasks_per_node=tasks_per_node,
        walltime=walltime, machine=m.key, module=m.module, mpi=m.mpi, sbatch=m.sbatch,
        srun_args=" ".join(m.srun_args), env=tuple(env))


def namelist(exp, res):
    return _env.get_template("namelist.atmosphere.j2").render(
        dt=res.dt, start_time=exp.start_time, run_duration=exp.run_duration,
        partition_prefix=res.partition_prefix,
        pio_num_iotasks=exp.pio_num_iotasks, pio_stride=exp.pio_stride)


def streams(exp, res):
    return _env.get_template("streams.atmosphere.j2").render(
        stem=res.stem, mesh=res.mesh, output=exp.output, io_type=exp.pio_io_type)

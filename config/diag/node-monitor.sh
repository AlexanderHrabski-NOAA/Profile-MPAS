#!/bin/bash
# Samples one node every INTERVAL seconds until $1/stop exists; one line per sample in
# $1/monitor/<host>.log. Started by the job card, one task per node, beside MPAS.
#
# Columns (tab separated):
#   epoch  load1  memavail_kB  mean_cpu_MHz  n_D_other  psi_cpu_some_avg10  n_D_mpas  top non-MPAS processes (%cpu:name ...)
# n_D_other counts processes other than MPAS's in uninterruptible I/O (D state), n_D_mpas the
# MPAS ranks in it. MPAS ranks sit in D state while they read or write files, so n_D_mpas is
# a measure of time lost to I/O, not a fault; n_D_other is what a hung mount or daemon looks like.
# What it can show: a node whose clocks drop (mean_cpu_MHz), that runs low on memory, whose
# CPU is contended (psi, a busy daemon in the last column), or stuck in I/O.
dir=${1:?usage: node-monitor.sh <diag dir>}
interval=${INTERVAL:-15}
host=$(hostname -s)
out=$dir/monitor/$host.log
mkdir -p "$dir/monitor"
while [ ! -e "$dir/stop" ]; do
    load=$(cut -d' ' -f1 /proc/loadavg)
    mem=$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)
    mhz=$(awk '/^cpu MHz/ {s+=$4; n++} END {if (n) printf "%.0f", s/n; else print 0}' /proc/cpuinfo)
    read -r nd_other nd_mpas < <(ps -eo stat=,comm= | awk '$1 ~ /^D/ {if ($2 == "mpas_atmosphere") m++; else o++} END {print o+0, m+0}')
    psi=$(awk '/^some/ {split($2,a,"="); print a[2]}' /proc/pressure/cpu 2>/dev/null)
    top=$(ps -eo pcpu=,comm= --sort=-pcpu | grep -v -E 'mpas_atmosphere|node-monitor|ps$|awk$|grep$|sort$|head$' \
          | head -3 | awk '{printf "%s:%s ", $1, $2}')
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$(date +%s)" "$load" "$mem" "$mhz" "$nd_other" "${psi:-NA}" "$nd_mpas" "$top" >> "$out"
    sleep "$interval"
done

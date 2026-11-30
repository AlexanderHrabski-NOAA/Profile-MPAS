/* Per-rank health probe for a Slurm allocation: finds slow ranks and slow nodes.
 *
 * Every rank runs the same fixed work, in lockstep (MPI_Barrier before each measurement), so
 * contention that only shows up when the whole node is busy is exercised, as in a real run:
 *   spin    a dependent floating-point chain: CPU-bound, no memory traffic
 *   triad   a[i] = b[i] + s*c[i] over 3 x 64 MB: memory-bandwidth-bound
 * One line per rank on stdout:
 *   host rank cpu naff spin_med_s spin_max_s triad_med_GBs triad_min_GBs freq_MHz
 * `cpu` is the core the rank ended on, `naff` how many CPUs it may run on (1 means pinned to
 * one hardware thread; 2 means a core with both siblings), `freq_MHz` the core's frequency
 * under load (0 if the kernel does not say). Summarize with diag-report.py.
 *
 * Built by the job card with $CC and run with the same srun placement as MPAS.
 */
#define _GNU_SOURCE
#include <mpi.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

#define REPS 5
#define SPIN_ITERS 300000000L
#define N (8L * 1024 * 1024)   /* doubles per array: 64 MB */
#define TRIAD_PASSES 10

static volatile double sink;

static double spin(long n) {
    double x = 1.0, y = 0.5;
    for (long i = 0; i < n; i++) {
        x = x * 1.0000001 + y;
        y = y * 0.9999999 + x * 1e-9;
    }
    return x + y;
}

static int cmp(const void *a, const void *b) {
    double d = *(const double *)a - *(const double *)b;
    return (d > 0) - (d < 0);
}

static double cpu_freq_mhz(int cpu) {
    char path[128];
    snprintf(path, sizeof path, "/sys/devices/system/cpu/cpu%d/cpufreq/scaling_cur_freq", cpu);
    FILE *f = fopen(path, "r");
    if (!f) return 0.0;
    double khz = 0.0;
    if (fscanf(f, "%lf", &khz) != 1) khz = 0.0;
    fclose(f);
    return khz / 1000.0;
}

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);

    char host[64];
    gethostname(host, sizeof host);
    for (char *p = host; *p; p++) if (*p == '.') { *p = 0; break; }

    cpu_set_t set;
    CPU_ZERO(&set);
    sched_getaffinity(0, sizeof set, &set);
    int naff = CPU_COUNT(&set);

    double *a = malloc(N * sizeof(double)), *b = malloc(N * sizeof(double)),
           *c = malloc(N * sizeof(double));
    if (!a || !b || !c) { fprintf(stderr, "%s %d: malloc failed\n", host, rank); MPI_Abort(MPI_COMM_WORLD, 1); }
    for (long i = 0; i < N; i++) { a[i] = 0.0; b[i] = 1.0; c[i] = 2.0; }   /* first touch */

    double ts[REPS], tr[REPS];
    sink = spin(SPIN_ITERS / 10);   /* warm up the core clock */
    for (int r = 0; r < REPS; r++) {
        MPI_Barrier(MPI_COMM_WORLD);
        double t0 = MPI_Wtime();
        sink = spin(SPIN_ITERS);
        ts[r] = MPI_Wtime() - t0;

        MPI_Barrier(MPI_COMM_WORLD);
        t0 = MPI_Wtime();
        for (int p = 0; p < TRIAD_PASSES; p++) {
            double s = 1.0 + p;
            for (long i = 0; i < N; i++) a[i] = b[i] + s * c[i];
            sink = a[N / 2];
        }
        tr[r] = 3.0 * sizeof(double) * N * TRIAD_PASSES / (MPI_Wtime() - t0) / 1e9;
    }
    int cpu = sched_getcpu();
    double freq = cpu_freq_mhz(cpu);

    qsort(ts, REPS, sizeof ts[0], cmp);
    qsort(tr, REPS, sizeof tr[0], cmp);
    printf("%s %d %d %d %.4f %.4f %.3f %.3f %.0f\n", host, rank, cpu, naff,
           ts[REPS / 2], ts[REPS - 1], tr[REPS / 2], tr[0], freq);
    fflush(stdout);
    MPI_Finalize();
    return 0;
}

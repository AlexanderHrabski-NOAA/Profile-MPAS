/* Communication probe: how long MPI communication takes at a given scale, with nothing else
 * going on. Run it at several node counts (and with different libfabric/MPI settings) and
 * compare. It contains no model code and no load imbalance: every test starts with a barrier
 * and every rank does identical work, so any time it measures is communication.
 *
 *   comm-probe <tasks per node>
 *
 * Tests (rank 0 prints one RESULT line per test; times are per iteration, in microseconds,
 * summarized over ranks):
 *   pingpong      one rank on each pair of adjacent nodes, nothing else running: the unloaded
 *                 one-way time between nodes (8 B for latency, 1 MB for bandwidth)
 *   allreduce     MPI_Allreduce of one double over all ranks;  barrier: MPI_Barrier
 *   exch          every rank exchanges messages with its neighbors the way a halo exchange
 *                 does (post all receives, post all sends, wait for all), one iteration being
 *                 one such exchange. Neighbor sets:
 *       near      6 ranks on the same node (intra-node only)
 *       far       2 ranks, the same slot on the next and previous node (inter-node only)
 *       halo      near, plus far for the first SURFACE ranks of each node: most halo
 *                 partners of a rank are on its node, and the ranks at the edge of a node's
 *                 patch of the grid also have partners on other nodes
 *   Sizes are bytes per message. A model halo message is a few KB to a few hundred KB.
 *
 * Each timing is the median of REPS repetitions per rank. "slowest" is the rank (and host)
 * with the largest value. "errors" counts messages whose contents arrived wrong (should be 0).
 */
#define _GNU_SOURCE
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define REPS 5
#define SURFACE 56
#define MAXPEERS 12
#define MAXBYTES (256 * 1024)

typedef struct { int n; int peer[MAXPEERS]; } Peers;

static int P, me, tpn, nodes;
static char *hosts;                     /* P x 16 characters, on rank 0 */

static int cmp_double(const void *a, const void *b) {
    double d = *(const double *)a - *(const double *)b;
    return (d > 0) - (d < 0);
}

/* Peers come in +/- pairs: index 2j is the neighbor at +offset, 2j+1 the one at -offset. The
 * message I send to peer k is received by that peer as its message from index k^1. */
static void add_pair(Peers *p, int plus, int minus) {
    p->peer[p->n++] = plus;
    p->peer[p->n++] = minus;
}

static void peers_near(Peers *p) {
    int base = (me / tpn) * tpn, l = me - base;
    for (int d = 1; d <= 3; d++) add_pair(p, base + (l + d) % tpn, base + (l - d + tpn) % tpn);
}

static void peers_far(Peers *p, int m) {
    add_pair(p, (me + m * tpn) % P, ((me - m * tpn) % P + P) % P);
}

static void peers_halo(Peers *p) {
    peers_near(p);
    if (me % tpn < SURFACE) peers_far(p, 1);
}

/* One exchange iteration: post receives, post sends, wait. */
static void exchange(const Peers *p, char *sbuf, char *rbuf, size_t bytes) {
    MPI_Request req[2 * MAXPEERS];
    int n = 0;
    for (int k = 0; k < p->n; k++)
        MPI_Irecv(rbuf + (size_t)k * bytes, (int)bytes, MPI_BYTE, p->peer[k], k ^ 1, MPI_COMM_WORLD, &req[n++]);
    for (int k = 0; k < p->n; k++)
        MPI_Isend(sbuf + (size_t)k * bytes, (int)bytes, MPI_BYTE, p->peer[k], k, MPI_COMM_WORLD, &req[n++]);
    MPI_Waitall(n, req, MPI_STATUSES_IGNORE);
}

/* Summarize one value per rank (negative = this rank did not take part) and print on rank 0. */
static void summarize(const char *name, size_t bytes, int nmin, int nmax, int iters, double v, long errors) {
    double *all = NULL;
    if (me == 0) all = malloc(P * sizeof(double));
    MPI_Gather(&v, 1, MPI_DOUBLE, all, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    long total_errors = 0;
    MPI_Reduce(&errors, &total_errors, 1, MPI_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
    if (me == 0) {
        double *vals = malloc(P * sizeof(double));
        int n = 0, slow = 0;
        for (int r = 0; r < P; r++) {
            if (all[r] < 0) continue;
            vals[n++] = all[r];
            if (all[r] > all[slow] || all[slow] < 0) slow = r;
        }
        qsort(vals, n, sizeof(double), cmp_double);
        printf("RESULT test=%s bytes=%zu nbr=%d-%d iters=%d ranks=%d min=%.2f median=%.2f max=%.2f "
               "slowest=%d@%.16s errors=%ld\n", name, bytes, nmin, nmax, iters, n, vals[0],
               vals[n / 2], vals[n - 1], slow, hosts + 16 * slow, total_errors);
        fflush(stdout);
        free(vals);
        free(all);
    }
}

static double median_of(double *t, int n) {
    qsort(t, n, sizeof(double), cmp_double);
    return t[n / 2];
}

static void run_exchange(const char *name, const Peers *p, size_t bytes, int iters, char *sbuf, char *rbuf) {
    int nmin, nmax;
    MPI_Allreduce(&p->n, &nmin, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    MPI_Allreduce(&p->n, &nmax, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);

    /* Stamp each outgoing message and check one exchange: a wrong pairing would show here. */
    long errors = 0;
    for (int k = 0; k < p->n; k++) {
        long long *s = (long long *)(sbuf + (size_t)k * bytes);
        s[0] = (long long)me * 100 + k;
    }
    exchange(p, sbuf, rbuf, bytes);
    for (int k = 0; k < p->n; k++) {
        long long got = *(long long *)(rbuf + (size_t)k * bytes);
        if (got != (long long)p->peer[k] * 100 + (k ^ 1)) errors++;
    }

    for (int i = 0; i < 10; i++) exchange(p, sbuf, rbuf, bytes);          /* warm up */
    double t[REPS];
    for (int rep = 0; rep < REPS; rep++) {
        MPI_Barrier(MPI_COMM_WORLD);
        double t0 = MPI_Wtime();
        for (int i = 0; i < iters; i++) exchange(p, sbuf, rbuf, bytes);
        t[rep] = (MPI_Wtime() - t0) / iters * 1e6;
    }
    summarize(name, bytes, nmin, nmax, iters, median_of(t, REPS), errors);
}

static void run_pingpong(size_t bytes, int iters, char *buf) {
    int node = me / tpn, slot = me % tpn;
    int role = 0, partner = -1;                  /* 1: starts the exchange, 2: answers it */
    if (slot == 0 && node + (node % 2 == 0) < nodes) {
        role = node % 2 == 0 ? 1 : 2;
        partner = role == 1 ? me + tpn : me - tpn;
    }
    double t[3], v = -1.0;
    for (int rep = 0; rep < 3; rep++) {
        MPI_Barrier(MPI_COMM_WORLD);
        double t0 = MPI_Wtime();
        if (role == 1) {
            for (int i = 0; i < iters; i++) {
                MPI_Send(buf, (int)bytes, MPI_BYTE, partner, 7, MPI_COMM_WORLD);
                MPI_Recv(buf, (int)bytes, MPI_BYTE, partner, 8, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            }
            t[rep] = (MPI_Wtime() - t0) / iters / 2 * 1e6;       /* one way */
        } else if (role == 2) {
            for (int i = 0; i < iters; i++) {
                MPI_Recv(buf, (int)bytes, MPI_BYTE, partner, 7, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                MPI_Send(buf, (int)bytes, MPI_BYTE, partner, 8, MPI_COMM_WORLD);
            }
            t[rep] = 0;
        } else {
            t[rep] = 0;
        }
    }
    if (role == 1) v = median_of(t, 3);
    summarize("pingpong", bytes, 1, 1, iters, v, 0);
}

static void run_collective(const char *name, int iters) {
    double x = 1.0, y;
    for (int i = 0; i < 20; i++) MPI_Allreduce(&x, &y, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    double t[REPS];
    for (int rep = 0; rep < REPS; rep++) {
        MPI_Barrier(MPI_COMM_WORLD);
        double t0 = MPI_Wtime();
        for (int i = 0; i < iters; i++) {
            if (name[0] == 'a') MPI_Allreduce(&x, &y, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
            else MPI_Barrier(MPI_COMM_WORLD);
        }
        t[rep] = (MPI_Wtime() - t0) / iters * 1e6;
    }
    summarize(name, name[0] == 'a' ? sizeof(double) : 0, 0, 0, iters, median_of(t, REPS), 0);
}

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &me);
    MPI_Comm_size(MPI_COMM_WORLD, &P);
    if (argc < 2 || (tpn = atoi(argv[1])) < 8 || P % tpn != 0) {
        if (me == 0) fprintf(stderr, "usage: comm-probe <tasks per node, at least 8, dividing the rank count>\n");
        MPI_Abort(MPI_COMM_WORLD, 2);
    }
    nodes = P / tpn;

    char host[16] = "";
    const char *name = getenv("SLURMD_NODENAME");
    if (name) strncpy(host, name, 15); else gethostname(host, 15);
    host[15] = 0;
    if (me == 0) hosts = malloc(16 * (size_t)P);
    MPI_Gather(host, 16, MPI_CHAR, hosts, 16, MPI_CHAR, 0, MPI_COMM_WORLD);

    char *sbuf = malloc((size_t)MAXPEERS * MAXBYTES), *rbuf = malloc((size_t)MAXPEERS * MAXBYTES);
    if (!sbuf || !rbuf) { fprintf(stderr, "%s: out of memory\n", host); MPI_Abort(MPI_COMM_WORLD, 3); }
    memset(sbuf, 1, (size_t)MAXPEERS * MAXBYTES);
    memset(rbuf, 0, (size_t)MAXPEERS * MAXBYTES);

    if (me == 0) {
        printf("# comm-probe ranks=%d tasks_per_node=%d nodes=%d\n", P, tpn, nodes);
        fflush(stdout);
    }

    if (nodes >= 2) {
        run_pingpong(8, 2000, sbuf);
        run_pingpong(1 << 20, 50, sbuf);
    }
    run_collective("allreduce", 500);
    run_collective("barrier", 500);

    struct { const char *name; int kind; size_t bytes; int iters; } tests[] = {
        {"exch_near", 0, 8 * 1024, 300}, {"exch_far", 1, 8 * 1024, 300}, {"exch_far", 1, 64 * 1024, 100},
        {"exch_halo", 2, 8 * 1024, 300}, {"exch_halo", 2, 64 * 1024, 100}, {"exch_halo", 2, 256 * 1024, 40},
    };
    for (size_t i = 0; i < sizeof tests / sizeof tests[0]; i++) {
        if (tests[i].kind != 0 && nodes < 2) {          /* no other node to talk to */
            if (me == 0) printf("SKIP test=%s bytes=%zu reason=needs-2-nodes\n", tests[i].name, tests[i].bytes);
            continue;
        }
        Peers p = {0};
        if (tests[i].kind == 0) peers_near(&p);
        else if (tests[i].kind == 1) peers_far(&p, 1);
        else peers_halo(&p);
        run_exchange(tests[i].name, &p, tests[i].bytes, tests[i].iters, sbuf, rbuf);
    }

    MPI_Finalize();
    return 0;
}

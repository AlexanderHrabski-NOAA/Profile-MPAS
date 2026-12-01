import csv
import sys
from pathlib import Path

import pytest

import logsynth
from mpas_profile import analysis, viz

pytest.importorskip("matplotlib")

SAMPLE = Path(__file__).parent / "data" / "log.atmosphere.sample.out"


@pytest.fixture(autouse=True)
def headless(monkeypatch):
    monkeypatch.setenv("MPLBACKEND", "Agg")
    yield
    plt = sys.modules.get("matplotlib.pyplot")       # absent when a test hides matplotlib
    if plt is not None:
        plt.close("all")


@pytest.fixture
def study(tmp_path):
    return logsynth.write_study(tmp_path / "s", node_counts=(1, 2, 4))


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def _title(ax):
    """An axes' title wherever it sits (the left location comes from viz's rcParams)."""
    return ax.get_title("left") or ax.get_title()


def png_ok(path):
    return path.exists() and path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_single_run_save(tmp_path, capsys):
    out = tmp_path / "out"
    viz.main([str(SAMPLE), "--save", str(out)])
    assert png_ok(out / "overview.png") and png_ok(out / "components.png")
    assert not (out / "scaling.png").exists()
    (row,) = read_csv(out / "results.csv")
    assert float(row["wall_s"]) == 6863.79492 and row["status"] == "ok"
    assert row["nodes"] == ""                            # unknown without provenance
    timers = read_csv(out / "timers.csv")
    assert len(timers) == 32 and timers[0]["path"] == "total time"
    shown = capsys.readouterr().out
    assert "1 run(s)" in shown and "wrote" in shown


def test_study_save_has_every_study_figure(study, tmp_path):
    out = tmp_path / "out"
    viz.main([str(study), "--save", str(out)])
    for name in ("scaling", "breakdown", "breakdown_seconds", "imbalance", "imbalance_components",
                "quality", "steps"):
        assert png_ok(out / f"{name}.png"), name
    rows = read_csv(out / "results.csv")
    assert [int(r["ranks"]) for r in rows] == [96, 192, 384]
    assert all(r["status"] == "ok" and float(r["sim_days_per_day"]) > 0 for r in rows)
    assert float(rows[0]["node_hours_per_sim_day"]) > 0
    assert {t["run"] for t in read_csv(out / "timers.csv")} == {r["name"] for r in rows}


def test_format_and_no_csv(study, tmp_path):
    out = tmp_path / "out"
    viz.main([str(study), "--save", str(out), "--format", "svg", "--no-csv"])
    assert (out / "scaling.svg").read_text().lstrip().startswith(("<?xml", "<svg"))
    assert not list(out.glob("*.csv")) and not list(out.glob("*.png"))


def test_same_size_runs_are_a_comparison_not_scaling(tmp_path):
    root = tmp_path / "io"
    for name, kw in (("with_out", {}), ("less_out", {"outputs": 1})):
        logsynth.write_experiment(root, name, 2, **kw)
    out = tmp_path / "out"
    viz.main([str(root), "--save", str(out)])
    assert not (out / "scaling.png").exists()
    assert png_ok(out / "breakdown.png") and png_ok(out / "quality.png")


def test_two_series_get_a_legend_and_distinct_colors(tmp_path):
    root = tmp_path / "mix"
    for n in (1, 2, 4):
        logsynth.write_experiment(root, f"nat{n}", n, profile="native")
        logsynth.write_experiment(root, f"sca{n}", n, profile="scalasca")
    runs = analysis.load_runs([root])
    import matplotlib.pyplot as plt
    figs = viz.build_figures(plt, runs)
    assert set(figs) == set(("scaling", "breakdown", "breakdown_seconds", "imbalance", "imbalance_components",
                "quality", "steps"))
    legend = figs["scaling"].axes[0].get_legend()
    assert legend is not None and len(legend.get_texts()) == 2
    assert any("mixed" in t.get_text() for t in figs["scaling"].texts)


def test_bars_are_clustered_by_rank_count_with_one_bar_per_series(tmp_path):
    root = tmp_path / "tpn"
    for n in (16, 32, 64):
        for tpn in (96, 192):
            logsynth.write_experiment(root, f"n{n}x{tpn}", n, tasks_per_node=tpn)
    runs = analysis.load_runs([root])
    lay = viz._Layout(runs)
    assert lay.grouped and lay.tags == ["96/node", "192/node"]    # numeric order, not "192" < "96"
    assert lay.slots == [1536, 3072, 6144, 12288]
    by_ranks = {}
    for r, x in zip(runs, lay.xs):
        by_ranks.setdefault(r.ntasks, []).append(x)
    assert len(by_ranks[3072]) == 2 and len(set(by_ranks[3072])) == 2   # 16x192 and 32x96
    assert all(int(x) == lay.slots.index(k) or abs(x - lay.slots.index(k)) < 0.5
               for k, xs in by_ranks.items() for x in xs)
    import matplotlib.pyplot as plt
    figs = viz.build_figures(plt, runs)
    thr = figs["quality"].axes[0]                                 # time per forecast day
    assert [t.get_text() for t in thr.get_legend().get_texts()] == ["96/node", "192/node"]
    assert [t.get_text() for t in thr.get_xticklabels()] == ["1536", "3072", "6144", "12288"]


def test_repeated_rank_counts_fall_back_to_one_bar_per_run(tmp_path):
    root = tmp_path / "rep"
    for name in ("a", "b"):
        logsynth.write_experiment(root, name, 1, outputs=1 if name == "b" else 12)
    lay = viz._Layout(analysis.load_runs([root]))
    assert not lay.grouped and lay.xs == [0, 1]


def test_incomplete_runs_do_not_break_the_figures(tmp_path):
    root = tmp_path / "bad"
    logsynth.write_experiment(root, "good", 1)
    logsynth.write_experiment(root, "crashed", 2, complete=False)
    out = tmp_path / "out"
    viz.main([str(root), "--save", str(out)])
    assert png_ok(out / "breakdown.png") and png_ok(out / "quality.png")
    assert png_ok(out / "steps.png") and png_ok(out / "imbalance.png")
    assert png_ok(out / "imbalance_components.png")
    rows = {r["name"]: r for r in read_csv(out / "results.csv")}
    assert rows["crashed"]["status"] == "incomplete" and rows["crashed"]["wall_s"] == ""
    # and a lone crashed run still plots
    out2 = tmp_path / "out2"
    viz.main([str(root / "crashed"), "--save", str(out2)])
    assert png_ok(out2 / "overview.png") and png_ok(out2 / "components.png")


def test_x_nodes_and_fallback(study, tmp_path, capsys):
    viz.main([str(study), "--save", str(tmp_path / "a"), "--x", "nodes", "--no-csv"])
    assert png_ok(tmp_path / "a" / "scaling.png")
    bare = tmp_path / "bare"
    for n in (1, 2):
        logsynth.write_experiment(bare, f"b{n}", n, provenance=False)
    capsys.readouterr()
    viz.main([str(bare), "--save", str(tmp_path / "b"), "--x", "nodes", "--no-csv"])
    assert "--x nodes needs provenance.yaml" in capsys.readouterr().out
    assert png_ok(tmp_path / "b" / "scaling.png")


def test_no_display_without_save_explains_itself(study):
    with pytest.raises(SystemExit) as e:
        viz.main([str(study)])
    assert "--save" in str(e.value) and "display" in str(e.value)


def test_default_is_interactive_windows(study, monkeypatch):
    import matplotlib.pyplot as plt
    shown = []
    monkeypatch.setattr(viz, "NON_INTERACTIVE", set())     # pretend a display exists
    monkeypatch.setattr(plt, "show", lambda *a, **k: shown.append(len(plt.get_fignums())))
    viz.main([str(study)])
    assert shown == [7]                                    # one show() with all seven figures


def test_missing_matplotlib_still_writes_csv(study, tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "matplotlib", None)   # `import matplotlib` now fails
    out = tmp_path / "out"
    with pytest.raises(SystemExit) as e:
        viz.main([str(study), "--save", str(out)])
    assert "matplotlib" in str(e.value)
    assert len(read_csv(out / "results.csv")) == 3


def test_bad_paths_exit_cleanly(tmp_path):
    with pytest.raises(SystemExit) as e:
        viz.main([str(tmp_path / "nope")])
    assert "no such file" in str(e.value)
    (tmp_path / "empty").mkdir()
    with pytest.raises(SystemExit) as e:
        viz.main([str(tmp_path / "empty")])
    assert "No log.atmosphere.0000.out" in str(e.value)


def test_summary_table_lists_runs_and_notes(study, capsys):
    viz.print_summary(analysis.load_runs([study]))
    text = capsys.readouterr().out
    assert "60km_native_n4x96" in text and "sim d/d" in text
    assert "note:" not in text                            # all complete, all native


def test_x_nodes_clusters_bars_by_node_count(tmp_path):
    root = tmp_path / "tpn"
    for n in (16, 22, 32):
        for tpn in (96, 192):
            logsynth.write_experiment(root, f"n{n}x{tpn}", n, tasks_per_node=tpn)
    runs = analysis.load_runs([root])
    by_ranks = viz._Layout(runs)
    by_nodes = viz._Layout(runs, "nodes")
    assert by_ranks.slots == [1536, 2112, 3072, 4224, 6144]       # 16x192 and 32x96 share 3072
    assert by_nodes.grouped and by_nodes.slots == [16, 22, 32]
    assert by_nodes.xlabel == "nodes" and by_ranks.xlabel == "MPI ranks"
    assert len(by_nodes.slots) == 3 and len({round(x) for x in by_nodes.xs}) == 3
    import matplotlib.pyplot as plt
    figs = viz.build_figures(plt, runs, "nodes")
    for name, ax_index in (("breakdown", 0), ("breakdown", 1), ("imbalance", 0),
                           ("imbalance", 1), ("quality", 0), ("quality", 1)):
        ax = figs[name].axes[ax_index]
        ax.figure.canvas.draw()                             # log axes label their ticks at draw
        assert [t.get_text() for t in ax.get_xticklabels()] == ["16", "22", "32"], (name, ax_index)
        assert ax.get_xlabel() == "nodes"


def test_x_nodes_labels_single_series_by_node_count(study):
    runs = analysis.load_runs([study])
    assert viz._Layout(runs, "nodes").labels == ["1", "2", "4"]
    assert viz._Layout(runs).labels == ["96", "192", "384"]


def _stack_totals(ax, n):
    """Height of each of the n stacked bars (bar i is centered on x = i)."""
    return [sum(p.get_height() for p in ax.patches if round(p.get_x() + p.get_width() / 2) == i)
            for i in range(n)]


def test_breakdown_bars_each_add_to_100_percent(study):
    import matplotlib.pyplot as plt
    runs = analysis.load_runs([study])
    fig = viz.build_figures(plt, runs)["breakdown"]
    assert len(fig.axes) == 3
    for ax in fig.axes:
        assert _stack_totals(ax, len(runs)) == pytest.approx([100.0] * len(runs))
    assert [ax.get_ylabel() for ax in fig.axes] == ["% of total run time"] * 2 + [
        "% of physics driver time"]
    legend = lambda ax: [t.get_text() for t in ax.get_legend().get_texts()]   # noqa: E731
    assert legend(fig.axes[1])[-1] == "outside time integration"
    assert legend(fig.axes[2])[-1] == "physics driver (own time)"     # no "outside" slice


def test_breakdown_shows_every_component_and_physics_scheme(tmp_path):
    root = tmp_path / "real"
    for name in ("a", "b"):
        (root / name).mkdir(parents=True)
        (root / name / "log.atmosphere.0000.out").write_text(SAMPLE.read_text())
    import matplotlib.pyplot as plt
    runs = analysis.load_runs([root])
    fig = viz.build_figures(plt, runs)["breakdown"]
    legend = lambda ax: [t.get_text() for t in ax.get_legend().get_texts()]   # noqa: E731
    log = runs[0].log
    integ = [c.name for c in log.children("time integration")]
    physics = [c.name for c in log.children("physics driver")]
    assert len(integ) > 8 and len(physics) >= 8              # more than the palette has colors
    assert sorted(legend(fig.axes[1])[:-2]) == sorted(integ)
    assert sorted(legend(fig.axes[2])[:-1]) == sorted(physics)
    # slices beyond the palette are told apart by a hatch pattern
    hatches = {p.get_hatch() for p in fig.axes[1].patches}
    assert None in hatches and len(hatches) > 1
    for ax in fig.axes[1:]:
        assert _stack_totals(ax, len(runs)) == pytest.approx([100.0] * len(runs))


def test_shares_cover_the_whole_run():
    shares, scale = viz._shares(100.0, {"a": 30.0, "b": 20.0, "none": None})
    assert scale == 1.0 and shares == {"a": 30.0, "b": 20.0, viz.REST: 50.0}
    # parts that overshoot the whole (maxima over ranks) are scaled down to still sum to 100
    shares, scale = viz._shares(100.0, {"a": 70.0, "b": 40.0, "neg": -5.0})
    assert scale == pytest.approx(1.1) and sum(shares.values()) == pytest.approx(100.0)
    assert shares[viz.REST] == 0.0 and "neg" not in shares
    assert viz._shares(None, {"a": 1.0}) == ({}, 1.0)


def test_imbalance_is_a_line_per_series_in_percent_of_run_time(tmp_path):
    root = tmp_path / "tpn"
    for n in (16, 32, 64):
        for tpn in (96, 192):
            logsynth.write_experiment(root, f"n{n}x{tpn}", n, tasks_per_node=tpn)
    runs = analysis.load_runs([root])
    import matplotlib.pyplot as plt
    ax = viz.build_figures(plt, runs, "nodes")["imbalance"].axes[0]
    assert ax.get_ylabel() == "% of total run time"
    assert [t.get_text() for t in ax.get_legend().get_texts()] == ["96/node", "192/node"]
    assert len(ax.lines) == 2
    for line, tpn in zip(ax.lines, (96, 192)):
        assert list(line.get_xdata()) == [16, 32, 64]
        expected = [r.summary["imbalance_lost_pct"] for r in runs if r.tasks_per_node == tpn]
        assert list(line.get_ydata()) == pytest.approx(expected) and all(v > 0 for v in expected)
    assert ax.get_ylim()[1] > max(max(line.get_ydata()) for line in ax.lines)


def test_imbalance_loss_adds_up_the_components(study):
    (run, *_) = analysis.load_runs([study])
    log = run.log
    parts = dict(analysis.imbalance_loss(run))
    assert "physics driver" not in parts                    # its schemes stand in for it
    assert parts["cu_ntiedtke"] == pytest.approx(
        (1 - log.timer("cu_ntiedtke").par_eff) * log.timer("cu_ntiedtke").total)
    s = run.summary
    assert s["imbalance_lost_s"] == pytest.approx(sum(parts.values()))
    assert s["imbalance_lost_pct"] == pytest.approx(100 * s["imbalance_lost_s"] / s["wall_s"])
    assert 0 < s["imbalance_lost_pct"] < 100


def test_same_size_runs_get_imbalance_bars_and_a_panel_per_run(tmp_path):
    root = tmp_path / "io"
    for name, kw in (("with_out", {}), ("less_out", {"outputs": 1})):
        logsynth.write_experiment(root, name, 2, **kw)
    import matplotlib.pyplot as plt
    figs = viz.build_figures(plt, analysis.load_runs([root]))
    assert figs["imbalance"].axes[0].patches and not figs["imbalance"].axes[0].lines
    assert figs["imbalance_components"].axes[0].patches
    assert sorted(_title(ax) for ax in figs["steps"].axes if ax.axison) == [
        "less_out", "with_out"]


def test_step_histograms_are_per_size_with_series_overlaid(tmp_path):
    root = tmp_path / "tpn"
    for n in (16, 22, 32):
        for tpn in (96, 192):
            logsynth.write_experiment(root, f"n{n}x{tpn}", n, tasks_per_node=tpn)
    runs = analysis.load_runs([root])
    import matplotlib.pyplot as plt
    fig = viz.build_figures(plt, runs, "nodes")["steps"]
    axes = [ax for ax in fig.axes if ax.axison]
    assert [_title(ax) for ax in axes] == ["16 nodes", "22 nodes", "32 nodes"]
    assert [t.get_text() for t in axes[0].get_legend().get_texts()] == ["96/node", "192/node"]
    for ax in axes:
        assert len(ax.patches) == 4                         # a filled and a line histogram x 2
        lo, hi = ax.get_xlim()
        assert lo < 1.0 < hi                                # 1 = the run's own median
        assert ax.get_xscale() == "log" and ax.get_yscale() == "log"
        assert ax.get_xlabel() == "step time / run median"
    by_ranks = viz.build_figures(plt, runs)["steps"]
    assert [_title(ax) for ax in by_ranks.axes if ax.axison][0] == "1536 ranks"


def test_step_histogram_survives_runs_without_steps(tmp_path):
    root = tmp_path / "bad"
    logsynth.write_experiment(root, "crashed", 1, complete=False)
    import matplotlib.pyplot as plt
    runs = analysis.load_runs([root])
    runs[0].log.step_times.clear()
    assert viz.fig_steps(plt, runs * 1) is not None


def _tpn_study(tmp_path, nodes=(16, 32, 64)):
    root = tmp_path / "tpn"
    for n in nodes:
        for tpn in (96, 192):
            logsynth.write_experiment(root, f"n{n}x{tpn}", n, tasks_per_node=tpn)
    return analysis.load_runs([root])


def test_imbalance_by_component_adds_up_to_the_total(tmp_path):
    runs = _tpn_study(tmp_path)
    import matplotlib.pyplot as plt
    fig = viz.build_figures(plt, runs, "nodes")["imbalance"]
    total_ax, stack_ax = fig.axes[:2]
    totals = {}
    for line in total_ax.lines:
        for x, y in zip(line.get_xdata(), line.get_ydata()):
            totals[(line.get_label(), x)] = y
    assert len(totals) == len(runs)
    # each bar's stack, keyed the same way: the cluster's x is the node count, its slot the series
    stacked = {}
    for p in stack_ax.patches:
        key = round(p.get_x() + p.get_width() / 2, 6)
        stacked[key] = stacked.get(key, 0.0) + p.get_height()
    assert sorted(stacked.values()) == pytest.approx(sorted(totals.values()))
    labels = [t.get_text() for t in stack_ax.get_legend().get_texts()]
    assert labels[-1] == "all other components" and "cu_ntiedtke" in labels


def test_imbalance_components_has_a_panel_per_top_component(tmp_path):
    runs = _tpn_study(tmp_path)
    import matplotlib.pyplot as plt
    fig = viz.build_figures(plt, runs, "nodes")["imbalance_components"]
    axes = [ax for ax in fig.axes if ax.axison]
    titles = [_title(ax).split("\n")[0] for ax in axes]
    table = viz._imbalance_table(runs)
    assert titles == viz._top_components(table, 8) and "physics driver" not in titles
    first = axes[0]
    assert [t.get_text() for t in first.get_legend().get_texts()] == ["96/node", "192/node"]
    expected = {tpn: [100 * (1 - r.log.timer(titles[0]).par_eff) for r in runs
                      if r.tasks_per_node == tpn] for tpn in (96, 192)}
    for line, tpn in zip(first.lines, (96, 192)):
        assert list(line.get_xdata()) == [16, 32, 64]
        assert list(line.get_ydata()) == pytest.approx(expected[tpn])
    assert len({ax.get_ylim() for ax in axes}) == 1          # one shared scale to compare on
    assert first.get_ylabel() == "imbalance, 1 − par_eff (%)"


def test_imbalance_figures_survive_runs_without_timer_tables(tmp_path):
    root = tmp_path / "bad"
    logsynth.write_experiment(root, "crashed", 1, complete=False)
    logsynth.write_experiment(root, "crashed2", 2, complete=False)
    import matplotlib.pyplot as plt
    runs = analysis.load_runs([root])
    assert viz.fig_imbalance(plt, runs) is not None
    assert viz.fig_imbalance_components(plt, runs) is not None


def test_quality_shows_wall_minutes_per_forecast_day(study):
    import matplotlib.pyplot as plt
    runs = analysis.load_runs([study])
    ax = viz.build_figures(plt, runs)["quality"].axes[0]
    assert ax.get_ylabel() == "wall minutes per forecast day (excluding startup)"
    heights = [p.get_height() for p in ax.patches]
    # total time minus `initialize`; output stays in
    expected = [(r.summary["wall_s"] - r.summary["initialize_s"]) / 60 / (r.summary["sim_s"] / 86400)
                for r in runs]
    assert heights == pytest.approx(expected)
    assert all(h < r.summary["wall_min_per_sim_day"] for h, r in zip(heights, runs))


def test_breakdown_seconds_has_the_same_stacks_in_absolute_time(study):
    import matplotlib.pyplot as plt
    runs = analysis.load_runs([study])
    figs = viz.build_figures(plt, runs)
    rel, ab = figs["breakdown"], figs["breakdown_seconds"]
    assert len(ab.axes) == 3
    assert [ax.get_ylabel() for ax in ab.axes] == ["seconds"] * 3
    assert ab.axes[0].get_ylim() != (0, 100)                    # not pinned to a percentage
    # same series, in the same order, so the two figures color a component alike
    names = lambda ax: [t.get_text() for t in ax.get_legend().get_texts()]   # noqa: E731
    for i in range(3):
        assert names(ab.axes[i]) == names(rel.axes[i])
        assert [p.get_facecolor() for p in ab.axes[i].patches[:len(runs)]] == \
               [p.get_facecolor() for p in rel.axes[i].patches[:len(runs)]]
    # the first two panels stack to each run's wall time, the third to the physics driver's
    for ax in ab.axes[:2]:
        assert _stack_totals(ax, len(runs)) == pytest.approx([r.summary["wall_s"] for r in runs])
    assert _stack_totals(ab.axes[2], len(runs)) == pytest.approx(
        [r.log.timer("physics driver").total for r in runs])
    # and relative to the relative figure, bar for bar
    for ax_ab, ax_rel, whole in ((ab.axes[0], rel.axes[0], lambda r: r.summary["wall_s"]),
                                 (ab.axes[1], rel.axes[1], lambda r: r.summary["wall_s"]),
                                 (ab.axes[2], rel.axes[2],
                                  lambda r: r.log.timer("physics driver").total)):
        for p_ab, p_rel in zip(ax_ab.patches, ax_rel.patches):
            run = runs[round(p_ab.get_x() + p_ab.get_width() / 2)]
            assert p_ab.get_height() == pytest.approx(p_rel.get_height() * whole(run) / 100)
    assert ab._suptitle.get_text().endswith("(seconds)")


def test_absolute_shares_are_not_scaled_to_fit():
    shares, scale = viz._shares(100.0, {"a": 70.0, "b": 40.0}, relative=False)
    assert shares == {"a": 70.0, "b": 40.0, viz.REST: 0.0} and scale == pytest.approx(1.1)
    shares, scale = viz._shares(100.0, {"a": 30.0}, relative=False)
    assert shares == {"a": 30.0, viz.REST: 70.0} and scale == 1.0

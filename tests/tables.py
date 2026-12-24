"""Recompute the numbers of the paper from the error of every program on every window.

    python tests/tables.py                 everything
    python tests/tables.py selection       Fig. 2a-e: does the judge order programs, and what does its pick gain?
    python tests/tables.py settings        Fig. 2f: the judge chooses a setting of OpenPIV
    python tests/tables.py table1          Table 1 (final test) and Extended Data Table 2 (earlier tests): discovered programs against rivals
    python tests/tables.py champions       Extended Data Table 3 and Fig. 4d-f: all champions on the final test
    python tests/tables.py distributions   Extended Data Table 5: errors without the cap
    python tests/tables.py pairs           Extended Data Table 4 and Fig. 3: pairs of searches that differ only in the score
    python tests/tables.py first_search    Fig. 4a,b: the first search in fluid flow
    python tests/tables.py ablation        Fig. 5: contribution of each idea
    python tests/tables.py checks          Methods, Statistics: whole recordings resampled, three tests, cameras, single attempts
    python tests/tables.py controls        E-RAFT by camera, the champions in spectra, the starting programs in fluid flow and
                                           the tuning of a starting program under the judge

Every result file holds, for each field, `error` (programs x windows, in the unit of the field, capped as described in
Methods), `programs`, `group` (windows that are resampled together) and `recording`.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

HERE = Path(__file__).parent
UNIT = {"fluid": "px", "events": "px/s", "spectra": "m/s", "stars": "of the flux"}
BEST = "best of: "                              # a rival whose best setting is chosen with the reference


def resampled(values, group, draws=10000):
    """Sums of `values` over groups, resampled with replacement."""
    n = group.max() + 1
    pick = np.random.default_rng(0).integers(0, n, (draws, n))
    return [np.bincount(group, v, n)[pick].sum(1) for v in values]


def difference(a, b, group):
    total, count = resampled((a - b, np.ones(len(a))), group)
    return (a - b).mean(), *np.percentile(total / count, [2.5, 97.5])


def ratio(a, b, group):
    A, B = resampled((a, b), group)
    return a.sum() / b.sum(), *np.percentile(A / B, [2.5, 97.5])


class Test:
    def __init__(self, name, field):
        Z = np.load(HERE / f"{name}.npz")
        self.name, self.field = name, field
        self.error, self.group = Z[f"{field}_error"].astype(float), Z[f"{field}_group"]
        self.programs, self.recording = [str(p) for p in Z[f"{field}_programs"]], Z[f"{field}_recording"]

    def row(self, program, rows=None):
        """Errors of a program; `best of: x, y` takes the program with the lowest mean error among those starting with x or y,
        on the windows `rows` (a boolean mask, all windows by default)."""
        rows = np.ones(len(self.group), bool) if rows is None else rows
        if program.startswith(BEST):
            starts = tuple(program[len(BEST):].split(", "))
            found = [i for i, p in enumerate(self.programs) if p.startswith(starts)]
            i = min(found, key=lambda i: self.error[i][rows].mean())
        else:
            i = self.programs.index(program)
        return self.programs[i], self.error[i][rows]

    def compare(self, first, second, camera=None):
        """`camera`: None for all windows, "driving" or "second" for the windows of one event camera."""
        rows = np.ones(len(self.group), bool) if camera is None else (np.char.startswith(self.recording.astype(str), "slider") == (camera == "second"))
        (a_name, a), (b_name, b) = self.row(first, rows), self.row(second, rows)
        group, recording = np.unique(self.group[rows], return_inverse=True)[1], self.recording[rows]
        value, low, high = ratio(a, b, group)
        recordings = np.unique(recording)
        lower = sum((a - b)[recording == r].mean() < 0 for r in recordings)
        print(f"   {self.field:8s} {a_name}  against  {b_name}{'' if camera is None else ', ' + camera + ' camera'}\n            {a.mean():.4g} against {b.mean():.4g} {UNIT[self.field]}, ratio {value:.3f} [{low:.3f}, {high:.3f}], "
              f"{100 * (value - 1):+.0f}%, lower in {lower} of {len(recordings)} recordings, {len(a)} windows")


def selection():
    """Fig. 2a-e: rank correlation between judged and true error, and the share of the possible gain when the judge or the usual
    score of the field picks one program per recording."""
    print("Fig. 2a-e")
    for field in UNIT:
        Z = np.load(HERE / f"selection_{field}.npz")
        J, T = Z["judged"].astype(float), Z["true"].astype(float)
        rows, pick = np.arange(len(J)), J.argmin(1)
        gain = 1 - (T[rows, pick] - T.min(1)) / (T.mean(1) - T.min(1))
        U = np.load(HERE / "selection_usual.npz")[f"{field}_usual"].astype(float).T          # the usual score of the field, recordings x programs
        usual = 1 - (T[rows, U.argmin(1)] - T.min(1)) / (T.mean(1) - T.min(1))
        print(f"   {field:8s} {T.size} pairs of program and recording: rank correlation {spearmanr(J.ravel(), T.ravel())[0]:.2f}, share of the possible gain {100 * gain.mean():.0f}% for the judge and {100 * usual.mean():.0f}% for the usual score")


def settings():
    """Fig. 2f: one of 52 settings of OpenPIV chosen without labels."""
    Z = np.load(HERE / "settings_openpiv.npz")
    e = Z["fluid_error"].astype(float).mean(1)
    programs = [str(p) for p in Z["fluid_programs"]]
    judge, usual, default, best = (programs.index(str(p)) for p in Z["fluid_picks"])
    print(f"Fig. 2f\n   chosen by known changes {e[judge]:.4f} px, by the usual image match {e[usual]:.4f}, default of the package {e[default]:.4f}, best setting {e[best]:.4f}; "
          f"settings differ by a factor of {e.max() / e.min():.1f}")


TABLE1 = [("final_test", "fluid", "fluid_1", BEST + "OpenPIV", None), ("final_test", "events", "events_1", BEST + "rival", "driving"), ("final_test", "events", "events_1", BEST + "rival", "second"),
          ("final_test", "spectra", "spectra_2", BEST + "rival h1, rival h2, rival h3, rival h4, rival h5, rival h6", None), ("final_test", "spectra", "spectra_2", "rival h7_template_tuned", None),
          ("final_test", "stars", "stars_1", BEST + "photutils", None), ("final_test", "stars", "stars_1", BEST + "start h", None)]
EARLIER = [("public_raftpiv", "fluid", "fluid_1 r15_exact_gradient_fast", BEST + "RAFT-PIV", None), ("parameter_search", "fluid", "fluid_1 r15_exact_gradient_fast", "tuned start p034", None),
           ("public_contrast", "events", "events_1", BEST + "contrast package", None), ("public_contrast", "events", "events_1", BEST + "MultiCM", None),
           ("events_200ms", "events", "events_long_2", "E-RAFT weights dsec, 200 ms of events", None), ("events_200ms", "events", "events_long_2", "E-RAFT weights dsec, 200 ms of events", "driving"),
           ("events_200ms", "events", "events_long_2", "E-RAFT weights dsec, 200 ms of events", "second"), ("public_serval", "spectra", "spectra_2", BEST + "SERVAL", None)]


def table1():
    print("Table 1, final test")
    for name, field, ours, rival, camera in TABLE1:
        Test(name, field).compare(ours, rival, camera)
    print("Extended Data Table 2, earlier tests")
    for name, field, ours, rival, camera in EARLIER:
        Test(name, field).compare(ours, rival, camera)


RIVALS = {"fluid": BEST + "OpenPIV", "events": BEST + "rival", "spectra": BEST + "rival h1, rival h2, rival h3, rival h4, rival h5, rival h6", "stars": BEST + "start h, photutils"}


def champions(name="final_test"):
    """Extended Data Table 2 and Fig. 4d-f: every champion, its scores without labels, its true error and the best rival.
    `disagreement.npz` holds, per champion and window, the distance between its answer and the median answer of the other
    champions of the field (capped like the error); no reference enters it."""
    print("Extended Data Table 3 and Fig. 4d-f")
    Z = np.load(HERE / f"{name}.npz")
    D = np.load(HERE / "disagreement.npz")
    points, every, names = [], [], []
    for field in UNIT:
        t = Test(name, field)
        rival_name, rival = t.row(RIVALS[field])
        searches, judged = [str(q) for q in Z[f"{field}_searches"]], Z[f"{field}_judged"].astype(float)
        final = Z[f"{field}_final_exam"].astype(float) if f"{field}_final_exam" in Z.files else None
        true = np.array([t.row(q)[1].mean() for q in searches])
        assert [str(q) for q in D[f"{field}_searches"]] == searches
        distance = D[f"{field}_distance"].astype(float).mean(1)
        every += [(a / distance.min(), e / true.min(), j / judged.min()) for a, e, j in zip(distance, true, judged)]
        print(f"   {field}: best rival {rival_name} {rival.mean():.4g} {UNIT[field]}")
        for i in np.argsort(judged):
            value, low, high = difference(t.row(searches[i])[1], rival, t.group)
            exam = "" if final is None else f"final exam {final[i]:.4g}  "
            print(f"      {searches[i]:18s} judged {judged[i]:.4g}  {exam}distance from the others {distance[i]:.4g}  true {true[i]:.4g}  against the best rival {value:+.4g} [{low:+.4g}, {high:+.4g}], {100 * (true[i] / rival.mean() - 1):+.0f}%")
        if final is not None:
            points += [(j / final.min(), e / true.min(), k / judged.min(), a / distance.min()) for j, e, k, a in zip(final, true, judged, distance)]
            print(f"      rank correlation with the true error inside the field: final exam {spearmanr(final, true)[0]:.2f}, judge that guided the searches {spearmanr(judged, true)[0]:.2f}")
        print(f"      rank correlation of the distance from the others with the true error inside the field: {spearmanr(distance, true)[0]:.2f}")
        names += searches
    F = np.array(points)
    print(f"   {len(F)} champions of fluid flow and event cameras, each relative to the best of its field: final exam {spearmanr(F[:, 0], F[:, 1])[0]:.2f}, judge that guided the searches {spearmanr(F[:, 2], F[:, 1])[0]:.2f}, distance from the others {spearmanr(F[:, 3], F[:, 1])[0]:.2f}")
    A = np.array(every)
    print(f"   all {len(A)} champions: distance from the others {spearmanr(A[:, 0], A[:, 1])[0]:.2f}, judge that guided the searches {spearmanr(A[:, 2], A[:, 1])[0]:.2f}")
    rest = np.array([q != "fluid_4" for q in names])
    twelve = rest[:len(F)]
    print(f"   without the search that exploited the judge: distance from the others {spearmanr(F[twelve, 3], F[twelve, 1])[0]:.2f} over {twelve.sum()} and {spearmanr(A[rest, 0], A[rest, 1])[0]:.2f} over {rest.sum()} champions")


def distributions():
    """Extended Data Table 5: median, upper percentiles and share of gross errors of the rival and the discovered program in every
    row of Table 1 and Extended Data Table 2. The values were computed from the raw answers, without the cap; the result files of
    this folder hold capped errors."""
    print("Extended Data Table 5")
    S = json.load(open(HERE / "error_distributions.json", encoding="utf-8"))
    for row in ("U1", "U2", "tuned_start", "events_driving", "events_second", "U4", "U5", "U6", "eraft_driving", "eraft_second", "U7", "U8", "U9", "U10", "U11"):
        r, p = S[row]["r"], S[row]["p"]
        print(f"   {S[row]['program']:34s} against {S[row]['rival'][:44]:44s} median {r['median']:.4g} / {p['median']:.4g}, 95th percentile {r['p95']:.4g} / {p['p95']:.4g}, "
              f"99th percentile {r['p99']:.4g} / {p['p99']:.4g}, gross errors {100 * r['share_at_cap']:.1f}% / {100 * p['share_at_cap']:.1f}%, mean without the cap {r['uncapped']:.4g} / {p['uncapped']:.4g} (rival / discovered)")


def pairs():
    """Extended Data Table 3 and Fig. 3: the champions of two searches that differ only in the score, and the starting program."""
    print("Extended Data Table 4 and Fig. 3")
    Z = np.load(HERE / "paired_searches.npz")
    for field in UNIT:
        t = Test("paired_searches", field)
        start = t.row(str(Z[f"{field}_start"]))[1]
        ours_a, usual_a, ours_b, usual_b = (str(q) for q in Z[f"{field}_champions"])
        for model, ours, usual in (("Claude Opus 5.5", ours_a, usual_a), ("DeepSeek-V4.1-Flash", ours_b, usual_b)):
            o, u = t.row(ours)[1], t.row(usual)[1]
            r, low, high = ratio(u, o, t.group)
            score, search = Z[f"{field}_score"].astype(float), usual.split(" ")[0] + " "
            rows = [i for i, p in enumerate(t.programs) if p.startswith(search)]
            print(f"   {field:8s} {model:20s} start {start.mean():.4g}, usual score {u.mean():.4g}, known changes {o.mean():.4g} {UNIT[field]}; usual score / known changes {r:.2f} [{low:.2f}, {high:.2f}]; "
                  f"usual score / start {ratio(u, start, t.group)[0]:.2f}, known changes / start {ratio(o, start, t.group)[0]:.2f}; "
                  f"rank correlation of the usual score with the true error over its {len(rows)} programs {spearmanr(score[rows], t.error[rows].mean(1))[0]:+.2f}")


def first_search():
    """Fig. 4a,b: the programs of the first search in fluid flow in the order in which they were written."""
    Z = np.load(HERE / "first_fluid_search.npz")
    seen, ways = Z["fluid_judged_as_seen"].astype(float), Z["fluid_three_ways"].astype(float)
    names, true = [str(p) for p in Z["fluid_programs"]][:len(seen)], Z["fluid_error"].astype(float)[:len(seen)].mean(1)
    print(f"Fig. 4a,b\n   {'program':38s} score seen   " + "   ".join(str(w) for w in Z["fluid_ways"]) + "   worst   true error (px)")
    for n, s, w, t in zip(names, seen, ways, true):
        print(f"   {n:38s} {s:.4f}       " + "    ".join(f"{v:.4f}" for v in w) + f"    {w.max():.4f}   {t:.4f}")


def ablation():
    """Fig. 5: change of the error when one idea is removed from a champion, in per cent of the champion's error."""
    print("Fig. 5")
    for field in UNIT:
        t = Test("ablation", field)
        champion = t.error[0]
        print(f"   {field}: champion {champion.mean():.4g} {UNIT[field]}")
        for name, e in zip(t.programs[1:], t.error[1:]):
            value, low, high = (100 * q / champion.mean() for q in difference(e, champion, t.group))
            print(f"      {name:84s} {value:+.0f}% [{low:+.0f}, {high:+.0f}]")


def checks():
    """Methods, Statistics: the rows of Table 1 and Extended Data Table 2 with whole recordings resampled; the fluid program against
    OpenPIV in three tests that lie 5, 7 and 10 frames from the development instants; and the champion of the search on small windows
    against programs written in a single attempt."""
    print("Table 1 and Extended Data Table 2 with whole recordings resampled")
    for name, field, ours, rival, camera in TABLE1 + EARLIER:
        t = Test(name, field)
        rows = np.ones(len(t.group), bool) if camera is None else (np.char.startswith(t.recording.astype(str), "slider") == (camera == "second"))
        (a_name, a), (b_name, b) = t.row(ours, rows), t.row(rival, rows)
        value, low, high = ratio(a, b, np.unique(t.recording[rows], return_inverse=True)[1])
        print(f"   {field:8s} {a_name}  against  {b_name[:46]}{'' if camera is None else ', ' + camera + ' camera'}: ratio {value:.3f} [{low:.3f}, {high:.3f}]")
    print("Fluid program against the best setting of OpenPIV in three tests")
    for name, ours, rival in (("paired_searches", "first run", "best rival: OpenPIV setting 24"), ("final_test", "fluid_1", BEST + "OpenPIV"), ("first_fluid_search", "fluid_1 r15_exact_gradient_fast", BEST + "OpenPIV")):
        Test(name, "fluid").compare(ours, rival)
    print("Champion of the search on small windows against single attempts")
    Test("single_attempts", "fluid").compare("r30_ensemble_linear_clip", BEST + "c1_")


def controls():
    """Results and Methods: the champions of stellar spectra against each other, the starting programs of fluid flow against the
    champions on the windows of the paired searches and of the final test, and the best starting program of the first fluid search
    tuned at random under the judge of that search (parameter_search.npz: the 17 finalists and the model's programs r15 and r16 on
    the windows of the earlier test of first_fluid_search.npz)."""
    print("Stellar spectra, final test: the reported champion against the other two of Claude Opus 5.5")
    t = Test("final_test", "spectra")
    for other in ("spectra_1", "spectra_hour"):
        value, low, high = difference(t.row("spectra_2")[1], t.row(other)[1], t.group)
        print(f"   spectra_2 - {other}: {value:+.2f} [{low:+.2f}, {high:+.2f}] m/s")
    print("Fluid flow: starting programs and champions")
    for name, start_names, champions in (("paired_searches", ("start s1_blend_of_windows", "start s2_translation_affine_blend", "start s3_multipass_deformation"),
                                          ("fluid_hour r16_pf05_softer", "fluid_deepseek r24", "first run")),
                                         ("final_test", ("start s1_blend_of_windows", "start s2_translation_affine_blend", "start s3_multipass_deformation"),
                                          ("fluid_1", "fluid_2", "fluid_3", "fluid_4", "fluid_hour", "fluid_deepseek"))):
        t = Test(name, "fluid")
        print(f"   {name}: " + ", ".join(f"{q} {t.row(q)[1].mean():.4f}" for q in start_names))
        for q in champions:
            for s_name in ("start s1_blend_of_windows", "start s2_translation_affine_blend"):
                value, low, high = ratio(t.row(q)[1], t.row(s_name)[1], t.group)
                print(f"      {q} / {s_name[6:8]}: {value:.3f} [{low:.3f}, {high:.3f}]")
    print("Tuning of the best starting program under the judge (17 finalists of 160 random settings)")
    t = Test("parameter_search", "fluid")
    model = t.row("fluid_1 r15_exact_gradient_fast")[1]
    finalists = [i for i, q in enumerate(t.programs) if not q.startswith("fluid_1 ")]
    E = t.error[finalists]
    tuned, best = t.row("tuned start p034")[1], E[E.mean(1).argmin()]
    print(f"   untuned start {t.row('untuned start p000')[1].mean():.4f}, tuned {tuned.mean():.4f}, best finalist by the reference {best.mean():.4f}, model {model.mean():.4f} px")
    for label, b in (("tuned", tuned), ("best finalist", best)):
        value, low, high = ratio(model, b, t.group)
        lower = sum((model - b)[t.recording == r].mean() < 0 for r in np.unique(t.recording))
        print(f"   model / {label}: {value:.3f} [{low:.3f}, {high:.3f}], lower in {lower} of {len(np.unique(t.recording))} conditions")
    seen = t.row("fluid_1 r16_sinc_upsampled_warp")[1]
    value, low, high = ratio(seen, tuned, t.group)
    print(f"   lowest score that the model saw (r16) / tuned: {value:.3f} [{low:.3f}, {high:.3f}]")


if __name__ == "__main__":
    ALL = {"selection": selection, "settings": settings, "table1": table1, "champions": champions, "distributions": distributions, "pairs": pairs, "first_search": first_search, "ablation": ablation, "checks": checks, "controls": controls}
    for name in sys.argv[1:] or ALL:
        ALL[name]()

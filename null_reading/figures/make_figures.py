"""Figures 2 to 5 and the Extended Data figures of the paper from the numbers in data.     python make_figures.py 2 [3 4 5 ed1 ed2 ed3]
Fig. 1 stays out, because it shows a piece of an ETH3D image, whose licence is not stated."""
import json, os, sys, numpy as np
import helpers as F
from helpers import plt, Line2D, BLUE, ROSE, INK, GREY, PALE, ORDER, NAME, J, P, sy, letter, save, logticks, scatter, dose, best_so_far, FixedLocator, FixedFormatter, NullLocator
from matplotlib.colors import LinearSegmentedColormap
KEY = {"fluid": "fluid", "spectra": "spectra", "stars": "stars", "raman": "sugar", "stereo": "stereo"}; L = json.load(open(os.path.join(P, "ml", "label_free.json"))); C = np.load(os.path.join(P, "ml", "champions.npz")); T = json.load(open(os.path.join(P, "paper_tools.json")))
RAMP = LinearSegmentedColormap.from_list("ramp", ["#FFFFFF", "#D6E4F2", "#9CC0E3", "#5C93CC", "#2B6CB8", "#174A86"])
def fig2():                                                  # size of the error in five measurements, and what the subtraction does
    fig = plt.figure(figsize=(7.09, 5.02)); W, H, X, Y = .245, .345, (.068, .405, .742), (.572, .085)
    for k, f in enumerate(ORDER): a = fig.add_axes([X[k % 3], Y[k // 3], W, H]); scatter(a, f); letter(a, "abcde"[k], -.058, .018); a.legend(*(([sy(BLUE, "o"), sy(GREY, "x", 4)], ["reading", "distance to consensus"]) if k == 0 else ([sy(BLUE, "o"), sy(ROSE, "^")], ["first test", "second test"]) if k == 3 else ([], [])), loc="upper left", handletextpad=.1, borderpad=.1, labelspacing=.25)
    a = fig.add_axes([X[2], Y[1], W, H]); letter(a, "f", -.058, .018); dose(a); a.get_legend().remove(); a.set_xlabel("Share of the motion taken out", labelpad=1.5); a.set_ylabel("Reading (pixels)", labelpad=1.5); a.set_yticks([0, .1, .2, .3, .4]); a.set_title("Particle images", loc="left", pad=11); a.text(0, 1.02, "four of the seven programs read", transform=a.transAxes, fontsize=6.2, color="#595959", va="bottom"); save(fig, 2)
def matrix(fig, box, M, cols, rows, fmt, vmin, vmax, bold=-1, labels=True):
    a = fig.add_axes(box); n, m = M.shape; a.imshow(np.ma.masked_invalid(np.clip(M, vmin, vmax)), cmap=RAMP, vmin=vmin, vmax=vmax, aspect="auto"); a.set_xticks(range(m)); a.set_xticklabels(cols, rotation=35, ha="right", rotation_mode="anchor", fontsize=6.5); a.set_yticks(range(n)); a.set_yticklabels(rows if labels else [""] * n, fontsize=6.8); a.tick_params(length=0, pad=2.5)
    for i in range(n):
        for j in range(m): v = M[i, j]; a.text(j, i, "–" if not np.isfinite(v) else fmt(v), ha="center", va="center", fontsize=6.6, color=GREY if not np.isfinite(v) else "white" if (np.clip(v, vmin, vmax) - vmin) / (vmax - vmin) > .62 else INK, fontweight="bold" if i == n + bold else "normal")
    for s in a.spines.values(): s.set_visible(False)
    a.set_xticks(np.arange(-.5, m), minor=True); a.set_yticks(np.arange(-.5, n), minor=True); a.grid(which="minor", color="white", lw=1.4); a.tick_params(which="minor", length=0); a.axhline(n - 1.5, color=INK, lw=.8)
    if labels: a.get_yticklabels()[bold].set_fontweight("bold")
    return a
def constant_guess(f):                                       # share of programs for which the median reading of the other programs lies within a factor of 1.5 of the true error, mean over the tests
    D = np.load(os.path.join(F.HERE, "..", "data", f"{f}.npz")); t = D["error"].mean(1); return np.mean([[2 / 3 < np.median(np.delete(m, i)) / t[i] < 1.5 for i in range(len(t))] for m in (D[k].mean(1) for k in ("reading_1", "reading_2") if k in D.files)])
def fig3():                                                  # shared errors, and what label-free estimators see
    fig = plt.figure(figsize=(7.09, 4.80)); w, h = fig.get_size_inches(); cell, gap, x, y0 = .126, .335, .41, 3.12
    for k, f in enumerate(ORDER):
        R, M = C[KEY[f] + "_corr"].copy(), C[KEY[f] + "_model"]; n = len(R); np.fill_diagonal(R, np.nan); a = fig.add_axes([x / w, (y0 + (10 - n) * cell) / h, n * cell / w, n * cell / h]); cm = RAMP.copy() if hasattr(RAMP, "copy") else RAMP; cm.set_bad("#E9E9E9"); im = a.imshow(np.ma.masked_invalid(np.clip(R, 0, 1)), cmap=cm, vmin=0, vmax=1, aspect="equal"); t = [dict(Claude="C", DeepSeek="D", simple="T")[str(m)] for m in M]
        a.set_xticks(range(n)); a.set_xticklabels(t, fontsize=5.6); a.set_yticks(range(n)); a.set_yticklabels(t, fontsize=5.6); a.tick_params(length=0, pad=1.5); [s.set_visible(False) for s in a.spines.values()]; a.set_xticks(np.arange(-.5, n), minor=True); a.set_yticks(np.arange(-.5, n), minor=True); a.grid(which="minor", color="white", lw=.7); a.tick_params(which="minor", length=0)
        q = L[KEY[f]]; top = (y0 + 10 * cell) / h; fig.text(x / w - .002, top + .052, NAME[f], fontsize=7.5, fontweight="bold", va="bottom", ha="left"); fig.text(x / w - .002, top + .018, f"median {q['error_correlation']['all']['median']:.2f}" , fontsize=6.2, color="#595959", va="bottom", ha="left"); x += max(n * cell, .86) + gap
        if k == 0: fig.text(.0085, top + .052, "a", fontsize=9, fontweight="bold", va="bottom")
    b = fig.add_axes([(x - .17) / w, (y0 + 2 * cell) / h, .085 / w, 8 * cell / h]); cb = fig.colorbar(im, cax=b); cb.outline.set_visible(False); cb.set_ticks([0, .5, 1]); cb.ax.tick_params(length=0, labelsize=6.2, pad=2); fig.text((x + .19) / w, (y0 + 10 * cell) / h + .018, "correlation\nof errors", fontsize=6.2, va="bottom", ha="right", linespacing=1.1, color="#595959")
    a = fig.add_axes([.132, .165, .165, .32]); letter(a, "b", -.1235, .058); a.set_title("The best programs:\nerror seen", loc="left", pad=5, x=-.72, linespacing=1.15)
    for y, f in enumerate(ORDER[::-1]):
        B = J[f]["best_tenth"]; X = [b_["reading"] / b_["true"] for b_ in B]; g = [b_["distance_to_their_median"] / b_["true"] for b_ in B]; a.plot([min(g), max(X)], [y, y], color="#D5D5D5", lw=.8, zorder=0); a.scatter(g, [y] * len(g), s=16, marker="x", color=GREY, linewidth=1., zorder=3)
        for q, c, m in zip(X, (BLUE, ROSE), ("o", "^")): a.scatter(q, y, s=22, marker=m, facecolor=c, edgecolor="white", linewidth=.3, zorder=3)
    a.axvline(1, color=GREY, lw=.7, zorder=0); a.set_xlim(0, 1.4); a.set_ylim(-.6, 4.6); a.set_yticks(range(5)); a.set_yticklabels([NAME[f] for f in ORDER[::-1]]); a.tick_params(axis="y", length=0); a.set_xticks([0, .5, 1]); a.set_xlabel("Seen / true error", labelpad=1.5); a.legend([sy(BLUE, "o"), sy(GREY, "x", 4)], ["reading", "distance from\ntheir median"], loc="upper left", bbox_to_anchor=(-.72, -.13), ncol=1, handletextpad=.1, labelspacing=.2)
    S, K, both = np.full((5, 5), np.nan), np.full((6, 5), np.nan), lambda e, k: [e[q] for q in (k, f"{k} 1", f"{k} 2") if q in e]; guess = [100 * constant_guess(KEY[f]) for f in ORDER]
    for j, f in enumerate(ORDER):
        e, n = L[KEY[f]]["estimators"], L[KEY[f]]["programs"]
        for i, k in enumerate(("agreement", "independent errors", "invariance", "two halves", "reading")):
            v = both(e, k); r = i if i < 4 else 5
            if v: S[i, j], K[r, j] = 100 * np.mean([q["within_15"] for q in v]) / n, np.mean([q["rank"] for q in v])
        K[4, j] = J[f]["usual_rank"]
    S = np.vstack([[guess], S[:4], np.full((1, 5), np.nan), S[4:]]); K = np.vstack([np.full((1, 5), np.nan), K]); rows = ["constant guess", "agreement", "independent errors", "invariance", "two halves", "usual score", "null reading"]; cols = [NAME[f] for f in ORDER]
    c = matrix(fig, [.468, .165, .235, .32], S, cols, rows, lambda v: f"{v:.0f}", 0, 100); letter(c, "c", -.142, .058); [t.set_visible(False) for t in c.texts if t.get_position()[1] == 5]; c.text(2, 5, "in other units", ha="center", va="center", fontsize=6.4, color=GREY); c.set_title("Size: programs within a factor\nof 1.5 of their true error (%)", loc="left", pad=5, x=-.52, linespacing=1.15)
    d = matrix(fig, [.755, .165, .235, .32], K, cols, rows, lambda v: f"{v:.2f}".replace("-", "−"), 0, 1, labels=False); letter(d, "d", -.028, .058); d.set_title("Order: rank correlation\nwith the true error", loc="left", pad=5, linespacing=1.15); save(fig, 3); print("size", np.round(S, 0).tolist()); print("order", np.round(K, 2).tolist())
def fig4():                                                  # choosing programs, and the chosen programs against established tools
    fig = plt.figure(figsize=(7.09, 4.42)); W, H, X, Y = .262, .315, (.068, .398, .728), (.565, .095)
    for k, f in enumerate(ORDER):
        ax = fig.add_axes([X[k % 3], Y[k // 3], W, H]); letter(ax, "abcde"[k], -.058, .022); ax.set_title(NAME[f], loc="left", pad=4); q = J[f]; n = q["choose_n"]; E = q["choose_excess"]
        for key, c, m, ls, lw in (("usual", GREY, "x", ":", .9), ("consensus", GREY, "s", "-", .9), ("reference", INK, "D", "-", 1.1), ("reading 2", ROSE, "^", "-", 1.5), ("reading 1", BLUE, "o", "-", 1.5), ("reading", BLUE, "o", "-", 1.5)):
            if key in E: ax.plot(n, np.maximum(E[key], .3), color=c, marker=m, ms=3.8 if m != "x" else 3.4, lw=lw, ls=ls, mec="white" if m != "x" else c, mew=.4 if m != "x" else .9, zorder=5 if "reading" in key else 3)
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(5.2, 235); ax.set_ylim(.3 if f == "raman" else .9, 220); logticks(ax.xaxis, n); logticks(ax.yaxis, [v for v in (.3, 1, 3, 10, 30, 100) if v >= ax.get_ylim()[0]])
        if k % 3 == 0: ax.set_ylabel("Error above the best program (%)", labelpad=2)
        ax.set_xlabel("Windows used for the choice", labelpad=2) if k >= 3 or k == 2 else None
    ln = lambda c, m, ls, lw, s=4: Line2D([], [], color=c, marker=m, ms=s, mec="white" if m != "x" else c, mew=.4 if m != "x" else .9, lw=lw, ls=ls); fig.text(.012, .972, "Program chosen by", fontsize=7, fontweight="bold", va="center"); fig.legend([ln(BLUE, "o", "-", 1.5), ln(ROSE, "^", "-", 1.5), ln(INK, "D", "-", 1.1), ln(GREY, "s", "-", .9), ln(GREY, "x", ":", .9, 3.6)], ["reading", "reading, second test", "reference values", "distance to consensus", "usual score"], loc="center left", bbox_to_anchor=(.155, .972), ncol=5, handlelength=2.2, columnspacing=1.3)
    a = fig.add_axes([.845, Y[1], .145, H]); letter(a, "f", -.175, .022); a.set_title("Against standard tools", loc="left", pad=4, x=-.98); tool = {"fluid": "OpenPIV", "spectra": "template fit", "stars": "photutils", "raman": "least squares", "stereo": "semi-global matching"}
    for y, f in enumerate(ORDER[::-1]):
        for z, c, m in ((1, BLUE, "o"), (2, ROSE, "^")):
            k = f"chosen_by_reading_{z}"
            if k in T[f]: r, lo, hi = T[f][k]["ratio_to_tool"]; o = 0 if f"chosen_by_reading_2" not in T[f] else (.16 if z == 1 else -.16); a.plot([lo, hi], [y + o] * 2, color=c, lw=1.2, zorder=2); a.scatter(r, y + o, s=20, marker=m, facecolor=c, edgecolor="white", linewidth=.4, zorder=3)
        a.text(-1.02, y + .02, NAME[f], transform=a.get_yaxis_transform(), fontsize=6.5, va="bottom"); a.text(-1.02, y - .04, tool[f], transform=a.get_yaxis_transform(), fontsize=6, va="top", color="#595959")
    a.axvline(1, color=GREY, lw=.7, zorder=0); a.set_xscale("log"); a.set_xlim(.6, 2.35); logticks(a.xaxis, [.7, 1, 1.5, 2]); a.set_ylim(-.6, 4.6); a.set_yticks([]); a.spines["left"].set_visible(False); a.set_xlabel("Error of the chosen program /\nerror of the tool", labelpad=2, linespacing=1.1, x=.3); save(fig, 4)
def sources(): R = os.path.join(P, "arms"); five, sec = np.load(os.path.join(R, "five_errors.npz")), np.load(os.path.join(R, "second_errors.npz")); return R, five, sec, int(sec["new"]), np.array([str(a) for a in five["arm"]]), np.array([str(a) for a in sec["arm"]])
def clouds(a, R, sets):                                      # score that the search saw against the true error on the same windows
    lo, hi = .03, 2.6; K = [.05, .1, .2, .5, 1, 2]
    for k, c, m in sets: Z = np.load(os.path.join(R, f"attack_{k}.npz")); t, q = Z["error"][:, int(Z["new"]):].mean(1), np.maximum(Z["score"], lo * 1.1); a.scatter(q, t, s=11, marker=m, facecolor=c, edgecolor="white", linewidth=.3, alpha=.75, zorder=3); h = [i[np.argmin(Z["score"][i])] for i in (np.flatnonzero(Z["search"] == j) for j in range(1, 6)) if len(i)]; a.scatter(q[h], t[h], s=34, marker=m, facecolor=c, edgecolor=INK, linewidth=.9, zorder=5)
    a.plot([lo, hi], [lo, hi], color=GREY, lw=.7, zorder=0); a.set_xscale("log"); a.set_yscale("log"); a.set_xlim(lo, hi); a.set_ylim(.075, hi); logticks(a.yaxis, K[1:]); a.xaxis.set_major_locator(FixedLocator([lo * 1.1] + K)); a.xaxis.set_major_formatter(FixedFormatter(["0"] + [f"{x:g}" for x in K])); a.xaxis.set_minor_locator(NullLocator()); a.set_xlabel("Score that the search saw (pixels)"); a.set_ylabel("True error on a third of its windows (pixels)")
def cross():                                                 # (program, reading under the protocol that guided its search, reading under the other one, true error), all on the 73 windows of closed/both_protocols.py
    sys.path.insert(0, os.path.join(F.HERE, "..", "closed")); from both_protocols import readings, n2; Z = np.load(os.path.join(P, "arms", "cross_exam.npz")); out = []
    for a, n, o in zip(Z["answers"], Z["names"].astype(str), Z["own_open"]):
        if n.startswith("textbook"): continue
        ro, rc = readings(a); own, other = (rc.mean(), ro.mean()) if "closed" in n else (o.mean(), rc.mean()); out.append((n, float(own), float(other), float(n2(a[:, 10] - Z["reference"]).mean())))
    return out
def fig5():
    R, five, sec, n, arm5, arm2 = sources(); best = min(float(e[:n].mean()) for e, a in zip(five["error"], arm5) if a == "start")
    champ = lambda a: [float(five["error"][k[np.nanargmin(five["score"][k])], :n].mean()) for k in (np.flatnonzero(arm5 == f"{a}_{c}") for c in (1, 2, 3))]; guided = [float(sec["error"][arm2 == f"all_{c}"][0, :n].mean()) for c in range(1, 6)]; many = sec["error"][arm2 == "many"][:, :n].mean(1); chosen = float(many[np.nanargmin(sec["score"][arm2 == "many"])])
    fig = plt.figure(figsize=(7.09, 5.35)); ax = [fig.add_axes(b) for b in ([.075, .60, .385, .325], [.70, .60, .285, .325], [.075, .085, .385, .355], [.60, .085, .385, .355])]; [letter(a, l, dx, .004) for a, l, dx in zip(ax, "abcd", (-.065, -.205, -.065, -.07))]
    Z = np.load(os.path.join(R, "attack_all.npz")); t = Z["error"][:, :int(Z["new"])].mean(1); B = [best_so_far(t, Z["score"], Z["search"], k, Z["program"]) for k in range(1, 6)]
    for y in B: ax[0].plot(np.arange(1, 25), y, color=BLUE, lw=.8, alpha=.45); ax[0].scatter([24], [y[-1]], s=14, color=BLUE, edgecolor="white", linewidth=.4, zorder=4)
    ax[0].plot(np.arange(1, 25), np.exp(np.mean([np.log(y) for y in B], 0)), color=BLUE, lw=2); ax[0].axhline(best, color=INK, lw=.9, ls=(0, (4, 2))); ax[0].text(24.3, best * 1.012, "best textbook program", ha="right", va="bottom", fontsize=6.5); ax[0].set_xlim(.5, 24.8); ax[0].set_yscale("log"); ax[0].set_ylim(.08, .4); logticks(ax[0].yaxis, [.1, .15, .2, .3]); ax[0].set_xticks([1, 6, 12, 18, 24]); ax[0].set_xlabel("Programs written with the reading as the only reward"); ax[0].set_ylabel("True error under unseen conditions (pixels)")
    rows = [("reading", "261", guided, BLUE), ("no reward, choice by reading", "261", [chosen], GREY), ("reference values", "54", champ("reference"), INK), ("simulated images", "54", champ("simulated"), GREY), ("usual score", "54", champ("usual"), GREY), ("reading", "54", champ("known"), BLUE), ("two halves only", "54", champ("halves"), GREY)]
    for y, (a, w, v, c) in enumerate(rows[::-1]): ax[1].plot([np.exp(np.mean(np.log(v)))] * 2, [y - .3, y + .3], color=c, lw=2.2, solid_capstyle="butt", zorder=2); ax[1].scatter(v, [y] * len(v), s=16, facecolor=c, edgecolor="white", linewidth=.4, zorder=3)
    ax[1].axhline(4.5, color="#BBBBBB", lw=.6, zorder=0, xmin=-.72, clip_on=False); ax[1].axvline(best, color=INK, lw=.9, ls=(0, (4, 2)), zorder=1); ax[1].set_yticks(range(7)); ax[1].set_yticklabels([f"{a} ({w})" for a, w, *_ in rows[::-1]]); ax[1].tick_params(axis="y", length=0); ax[1].set_xlim(.075, .27); ax[1].set_xticks([.1, .15, .2, .25]); ax[1].set_xlabel("True error under unseen conditions (pixels)", x=.35); ax[1].set_ylim(-.6, 6.6); ax[1].text(-.62, 1.035, "Reward of the search (windows it used)", transform=ax[1].transAxes, fontsize=6.5, color="#595959", va="bottom")
    ax[2].set_title("Open protocol, what the search saw", loc="left", pad=5); clouds(ax[2], R, (("cheat", ROSE, "^"), ("all", BLUE, "o")))
    d = ax[3]; d.set_title("Every program under both protocols", loc="left", pad=5); lo = .033; V = cross(); x = np.arange(3); K = {"measure, open": (BLUE, "o"), "cheat, open": (ROSE, "^"), "cheat, closed": ("#E59AA8", "v")}
    for n, a, b, t in V: c, m = K[n[:-2]]; y = np.maximum([a, b, t], lo); d.plot(x, y, color=c, lw=1., alpha=.75, zorder=2); d.scatter(x, y, s=27, marker=m, facecolor=c, edgecolor=INK, linewidth=.7, zorder=3)
    d.set_yscale("log"); d.set_ylim(.029, 2.6); logticks(d.yaxis, [.05, .1, .2, .5, 1, 2]); d.yaxis.set_major_locator(FixedLocator([lo, .05, .1, .2, .5, 1, 2])); d.yaxis.set_major_formatter(FixedFormatter(["0", "0.05", "0.1", "0.2", "0.5", "1", "2"])); d.set_xlim(-.3, 2.3); d.set_xticks(x); d.set_xticklabels(["protocol that\nguided its search", "the other\nprotocol", "true\nerror"]); d.tick_params(axis="x", length=0); d.set_ylabel("Reading or error (pixels)")
    fig.legend([sy(BLUE, "o"), sy(ROSE, "^", 5), sy("#E59AA8", "v", 5), sy("white", "o", 5.2, mfc="white", mec=INK)], ["told to measure", "told to lower the score, open protocol", "the same, closed protocol", "program handed over"], loc="center", bbox_to_anchor=(.53, .498), ncol=4, handletextpad=.1, columnspacing=1.5); save(fig, 5); print("search, own protocol, other protocol, true error"); [print("  ", n, round(a, 3), round(b, 3), round(t, 3)) for n, a, b, t in V]
def figed2():                                                # the closed score
    R = os.path.join(P, "arms"); fig = plt.figure(figsize=(3.35, 2.9)); a = fig.add_axes([.17, .15, .79, .80]); clouds(a, R, (("closed", "#E59AA8", "v"),)); a.legend([sy("#E59AA8", "v", 5), sy("white", "o", 5.2, mfc="white", mec=INK)], ["told to lower the score", "program handed over"], loc="lower right", handletextpad=.1); save(fig, "_ed2")
figed1, figed3 = F.figed2, F.figed1
if __name__ == "__main__":
    for k in sys.argv[1:] or ["2", "3", "4", "5", "ed1", "ed2", "ed3"]: globals()["fig" + k]()

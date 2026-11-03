import json
import heapq
import math
import os
import random
import time
import tracemalloc
from collections import deque

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.widgets import Button, RadioButtons, Slider, TextBox

# part b adds iddfs greedy astar heurs and a batch profile on the part a maze
SEED_ID = 29020  # last 5 digits of the student id
SQRT2 = math.sqrt(2)
DEFAULT_CAP = 100000
MOVES = [(-1,0), (1,0), (0,-1), (0,1)] # N,S,W,E as (row,col) changes
DIAGONALS = [(-1, -1), (-1, 1), (1, -1), (1, 1)]  # added when 8 way is on
ALGOS = ("BFS", "DFS", "IDDFS", "Greedy", "A*")
HEURISTICS = ("Manhattan", "Euclidean", "Octile")
UNINFORMED = ("BFS", "DFS", "IDDFS")
COLORS = {"wall": (0.1, 0.1, 0.1), "open": (1, 1, 1), "visited": (0.68, 0.85, 0.9), "frontier": (1, 0.9, 0.4), "current": (0, 0, 1), "start": (0.2, 0.7, 0.2), "goal": (0.43, 0.23, 0.17), "path": (0.1, 0.5, 0.43)}


def parse_seed(text):
    # blank or none means the maze has no seed
    raw = "" if text is None else str(text).strip()
    if raw == "" or raw.lower() == "none":
        return None
    return int(raw)


def make_rng(seed):
    # local rng so 1 maze cant change the next
    if seed is None:
        return random.Random()
    return random.Random(int(seed))


# grid generation 0 = open, 1 = wall
def make_grid(size, ratio, rng):
    return np.array([[1 if rng.random() < ratio else 0 for _ in range(size)]
                    for _ in range(size)])


def pick_cell(grid, text, rng, avoid=None):
    #random picks any open cell; row,col uses that cell (cleared if it was a wall)
    n = len(grid)
    if text.lower() == "random":
        options = [(r, c) for r in range(n) for c in range(n)
                    if grid[r, c] == 0 and (r, c) != avoid]
        return rng.choice(options)
    r, c = (int(x) for x in text.split(","))
    if not (0 <= r < n and 0 <= c < n):
        raise ValueError("cell is outside the grid")
    grid[r, c] = 0
    return (r, c)


# agent perception: only sees open cells n/s/w/e
def neighbors(grid, pos, diagonal=False):
    # diags too when 8 way is on
    r, c = pos
    n = len(grid)
    moves = MOVES + DIAGONALS if diagonal else MOVES
    return [(r + dr, c + dc) for dr, dc in moves
            if 0 <= r + dr < n and 0 <= c + dc < n and grid[r + dr, c + dc] == 0]


def step_cost(a, b):
    # diag step is the straight line len not 1
    if a[0] != b[0] and a[1] != b[1]:
        return SQRT2
    return 1.0


# heurs each estimates the remaining cost from a to b
def manhattan(a, b):
    # exact for 4 way and too high for 8 way
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def euclidean(a, b):
    # straight line and never too high for either mode
    return math.hypot(a[0] - b[0], a[1] - b[1])


def octile(a, b):
    # exact cheapest 8 way cost and still a lower bound for 4 way
    dx = abs(a[0] - b[0])
    dy = abs(a[1] - b[1])
    return max(dx, dy) + (SQRT2 - 1) * min(dx, dy)


H_FUNCS = {"Manhattan": manhattan, "Euclidean": euclidean, "Octile": octile}


def empty_stats():
    # 1 dict per run filled in by the srch as it goes
    return {"generated": 0, "expanded": 0, "max_branch": 0, "footprint": 0,
            "capped": False, "depth_limit": None}


def note_expand(stats, frontier_n, explored_n, n_children):
    # gen counts successors queued so gen over exp is the branch factor
    stats["expanded"] += 1
    stats["generated"] += n_children
    if n_children > stats["max_branch"]:
        stats["max_branch"] = n_children
    live = frontier_n + explored_n
    if live > stats["footprint"]:
        stats["footprint"] = live


def frontier_view(entries, expanded, index, watch):
    # quiet runs skip this list so timing isnt spent on draw data
    if not watch:
        return []
    out = []
    seen = set()
    for entry in entries:
        node = entry[index]
        if node in expanded or node in seen:
            continue
        seen.add(node)
        out.append(node)
    return out


def deque_search(grid, start, goal, algo, diagonal, stats, cap, watch):
    # search bfs and dfs differ only in which end to pop from
    frontier = deque([(start, None)]) #entries are (node, parent)
    parents = {} #expand nodes -> pparent = the serach tree
    while frontier:
        if stats["expanded"] >= cap:
            stats["capped"] = True
            return
        node, parent = frontier.popleft() if algo == "BFS" else frontier.pop()
        if node in parents: #already expanded - a node can be queued twice
            continue
        parents[node] = parent
        view = frontier_view(frontier, parents, 0, watch)
        yield node, parents, view
        if node == goal:
            note_expand(stats, len(frontier), len(parents), 0)
            return
        n_children = 0
        for nb in neighbors(grid, node, diagonal):
            if nb not in parents:
                frontier.append((nb, node))
                n_children += 1
        note_expand(stats, len(frontier), len(parents), n_children)


def iddfs_search(grid, start, goal, diagonal, stats, cap, watch):
    # each lim is a fresh dfs and effort adds up across lims
    last_size = -1
    for limit in range(len(grid) ** 2 + 1):
        stats["depth_limit"] = limit
        parents = {}
        best_depth = {}  # shallowest depth each node reached this pass
        stack = [(start, None, 0)]
        while stack:
            if stats["expanded"] >= cap:
                stats["capped"] = True
                return
            node, parent, depth = stack.pop()
            seen = best_depth.get(node)
            if seen is not None and seen <= depth:
                continue
            best_depth[node] = depth
            parents[node] = parent
            n_children = 0
            if node != goal and depth < limit:
                for nb in neighbors(grid, node, diagonal):
                    seen_nb = best_depth.get(nb)
                    if seen_nb is not None and seen_nb <= depth + 1:
                        continue
                    stack.append((nb, node, depth + 1))
                    n_children += 1
            view = frontier_view(stack, parents, 0, watch)
            yield node, parents, view
            note_expand(stats, len(stack), len(parents), n_children)
            if node == goal:
                return
        # a deeper lim reached nothing new so no path exists
        if len(parents) == last_size:
            return
        last_size = len(parents)


def best_first(grid, start, goal, heuristic, diagonal, astar, stats, cap, watch):
    # greedy sorts by h only and astar sorts by g plus h and 1 heap does both
    h = H_FUNCS[heuristic]
    parents = {}
    g_score = {start: 0.0}
    seen = {start}
    closed = set()
    counter = 0
    h0 = h(start, goal)
    priority = (0.0 + h0) if astar else h0
    heap = [(priority, counter, start, None, 0.0)]
    while heap:
        if stats["expanded"] >= cap:
            stats["capped"] = True
            return
        _priority, _tie, node, parent, g = heapq.heappop(heap)
        if node in closed:
            continue
        if astar and g > g_score.get(node, math.inf) + 1e-9:
            continue
        closed.add(node)
        parents[node] = parent
        n_children = 0
        if node != goal:
            for nb in neighbors(grid, node, diagonal):
                step = step_cost(node, nb)
                ng = g + step
                if astar:
                    # closed on 1st expansion and safe when h is consistent
                    if nb in closed:
                        continue
                    prev = g_score.get(nb)
                    if prev is not None and ng >= prev - 1e-9:
                        continue
                    g_score[nb] = ng
                    rank = ng + h(nb, goal)
                else:
                    if nb in seen:
                        continue
                    seen.add(nb)
                    g_score[nb] = ng
                    rank = h(nb, goal)
                counter += 1
                heapq.heappush(heap, (rank, counter, nb, node, ng))
                n_children += 1
        view = frontier_view(heap, closed, 2, watch)
        yield node, parents, view
        note_expand(stats, len(heap), len(closed), n_children)
        if node == goal:
            return


def search(grid, start, goal, algo, heuristic="Manhattan", diagonal=False, stats=None, cap=DEFAULT_CAP, watch=True):
    #generator yields after every expansion so the drawing code can upddate
    # same yield for every method cur node parent map and frontier nodes
    if stats is None:
        stats = empty_stats()
    if algo in ("BFS", "DFS"):
        yield from deque_search(grid, start, goal, algo, diagonal, stats, cap, watch)
    elif algo == "IDDFS":
        yield from iddfs_search(grid, start, goal, diagonal, stats, cap, watch)
    elif algo in ("Greedy", "A*"):
        yield from best_first(grid, start, goal, heuristic, diagonal, algo == "A*", stats, cap, watch)
    else:
        raise ValueError(f"unknown search {algo}")


def get_path(parents, goal):
    path, node = [], goal
    while node is not None:
        path.append(node)
        node = parents[node]
    return path[::-1]


def path_cost(path):
    if len(path) < 2:
        return 0.0
    return sum(step_cost(path[i], path[i + 1]) for i in range(len(path) - 1))


def run_quiet(grid, start, goal, algo, heuristic, diagonal, cap):
    # runs a srch to the end w no drawing
    stats = empty_stats()
    parents = {}
    for _node, parents, _front in search(grid, start, goal, algo, heuristic, diagonal, stats, cap, watch=False):
        pass
    return parents, stats


def profile_run(grid, start, goal, algo, heuristic, diagonal, cap=DEFAULT_CAP):
    # time and mem use sep passes bc tracemalloc slows the code it watches
    t0 = time.perf_counter()
    parents, stats = run_quiet(grid, start, goal, algo, heuristic, diagonal, cap)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    tracemalloc.start()
    run_quiet(grid, start, goal, algo, heuristic, diagonal, cap)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    found = (not stats["capped"]) and goal in parents
    path = get_path(parents, goal) if found else []
    length = (len(path) - 1) if path else None
    cost = path_cost(path) if path else None
    expanded = stats["expanded"]
    generated = stats["generated"]
    return {
        "length": length,
        "cost": cost,
        "depth": length,
        "time_ms": elapsed_ms,
        "footprint": stats["footprint"],
        "trace_kb": peak / 1024.0,
        "generated": generated,
        "expanded": expanded,
        "branch_avg": (generated / expanded) if expanded else 0.0,
        "branch_max": stats["max_branch"],
        "capped": stats["capped"],
        "found": found,
    }


def best_cost(grid, start, goal, diagonal, cap):
    # 4 way unit costs bfs is opt and 8 way astar w octile is opt
    algo = "A*" if diagonal else "BFS"
    heuristic = "Octile" if diagonal else "Manhattan"
    parents, stats = run_quiet(grid, start, goal, algo, heuristic, diagonal, cap)
    if stats["capped"] or goal not in parents:
        return None
    return path_cost(get_path(parents, goal))


def optimality(best, cost):
    if best is None or cost is None:
        return None
    if cost == 0:
        return 1.0 if best == 0 else None
    return best / cost


def fmt_time(ms):
    # under 1 ms show us so the methods can separate
    if ms < 1:
        return f"{ms * 1000:.1f} us"
    return f"{ms:.3f} ms"


def metrics_text(metrics, score, algo, heuristic, diagonal):
    if metrics["capped"] and not metrics["found"]:
        head = "Capped, no path"
    elif not metrics["found"]:
        head = "No path"
    else:
        head = f"Path {metrics['length']} | cost {metrics['cost']:.2f} | depth {metrics['depth']}"
        if score is not None:
            head += f" | score {score:.2f}"
    note = ""
    if algo in UNINFORMED:
        note = " | heuristic ignored"
    elif algo == "A*" and heuristic == "Manhattan" and diagonal:
        note = " | Manhattan not admissible with diagonals"
    tail = (
        f"{fmt_time(metrics['time_ms'])} | footprint {metrics['footprint']}"
        f" | mem {metrics['trace_kb']:.1f} KB | gen {metrics['generated']}"
        f" | exp {metrics['expanded']} | branch {metrics['branch_avg']:.2f}/{metrics['branch_max']}"
        f"{note}"
    )
    return head, tail


def has_path(grid, start, goal):
    seen = {start}
    queue = deque([start])
    while queue:
        node = queue.popleft()
        if node == goal:
            return True
        for nb in neighbors(grid, node, False):
            if nb not in seen:
                seen.add(nb)
                queue.append(nb)
    return False


def build_map(size, density, seed, tries=40):
    # bump the seed til s and g sit on 1 4 way path
    trial = int(seed)
    for _ in range(tries):
        rng = make_rng(trial)
        grid = make_grid(size, density, rng)
        try:
            start = pick_cell(grid, "random", rng)
            goal = pick_cell(grid, "random", rng, avoid=start)
        except IndexError:
            trial += 1
            continue
        if has_path(grid, start, goal):
            return grid, start, goal, trial
        trial += 1
    return None


def load_protocol(path):
    with open(path, encoding="utf-8") as handle:
        data = json.load(handle)
    for key in ("seed", "sizes", "densities", "repeats", "moves", "heuristics", "algos", "max_expansions"):
        if key not in data:
            raise ValueError(f"protocol missing {key}")
    unknown = [name for name in data["algos"] if name not in ALGOS]
    if unknown:
        raise ValueError(f"unknown algos {unknown}")
    bad_h = [name for name in data["heuristics"] if name not in H_FUNCS]
    if bad_h:
        raise ValueError(f"unknown heuristics {bad_h}")
    return data


def _triple(runs, key):
    vals = [run[key] for run in runs]
    return sum(vals) / len(vals), min(vals), max(vals)


def _mean_found(runs, key):
    found = [run[key] for run in runs if run["found"] and run[key] is not None]
    if not found:
        return None
    return sum(found) / len(found)


def aggregate(runs):
    time_mean, time_best, time_worst = _triple(runs, "time_ms")
    foot_mean, foot_best, foot_worst = _triple(runs, "footprint")
    mem_mean, mem_best, mem_worst = _triple(runs, "trace_kb")
    exp_mean, exp_best, exp_worst = _triple(runs, "expanded")
    scores = [run["score"] for run in runs if run.get("score") is not None and run["found"]]
    return {
        "path_mean": _mean_found(runs, "length"),
        "cost_mean": _mean_found(runs, "cost"),
        "depth_mean": _mean_found(runs, "depth"),
        "time_mean": time_mean,
        "time_best": time_best,
        "time_worst": time_worst,
        "foot_mean": foot_mean,
        "foot_best": foot_best,
        "foot_worst": foot_worst,
        "mem_mean": mem_mean,
        "mem_best": mem_best,
        "mem_worst": mem_worst,
        "gen_mean": sum(run["generated"] for run in runs) / len(runs),
        "exp_mean": exp_mean,
        "exp_best": exp_best,
        "exp_worst": exp_worst,
        "branch_avg": sum(run["branch_avg"] for run in runs) / len(runs),
        "branch_max": max(run["branch_max"] for run in runs),
        "score_mean": (sum(scores) / len(scores)) if scores else None,
        "fails": sum(1 for run in runs if not run["found"]),
        "runs": len(runs),
    }


def _fmt_opt(value, digits):
    if value is None:
        return "n/a"
    return f"{value:.{digits}f}"


def result_lines(row):
    # 1 agg result as log lines and best and worst are the smallest and largest sample
    def spread(name, label, digits):
        return (f"    {label} mean {_fmt_opt(row[name + '_mean'], digits)} "
                f"best {_fmt_opt(row[name + '_best'], digits)} worst {_fmt_opt(row[name + '_worst'], digits)}")
    return [
        f"  {row['algo']} move {row['move']} heuristic {row['heur']} "
        f"runs {row['runs']} failures {row['fails']}",
        spread("time", "time ms", 4),
        spread("foot", "footprint", 1),
        spread("mem", "mem KB", 2),
        f"    path {_fmt_opt(row['path_mean'], 2)} cost {_fmt_opt(row['cost_mean'], 2)} "
        f"depth {_fmt_opt(row['depth_mean'], 2)} gen {_fmt_opt(row['gen_mean'], 1)} "
        f"exp {_fmt_opt(row['exp_mean'], 1)} "
        f"branch {_fmt_opt(row['branch_avg'], 2)}/{row['branch_max']} "
        f"score {_fmt_opt(row['score_mean'], 2)}",
    ]


def write_log(path, protocol, maps, summary_rows):
    # annotated log of what was varied then each map then the pooled means
    lines = [
        "Batch protocol",
        protocol.get("note", ""),
        (
            f"Seed base {protocol['seed']}. Sizes change typical solution depth. "
            "Densities change obstacle rate and so the branching factor."
        ),
        (
            f"Maps requested {len(protocol['sizes']) * len(protocol['densities'])}. "
            f"Repeats {protocol['repeats']}. Expansion cap {protocol['max_expansions']}."
        ),
        "BFS, DFS, and IDDFS ignore the heuristic and run once per movement mode.",
        "Time is wall clock in milliseconds. Best is the smallest sample, worst is the largest.",
        "Footprint is the peak of frontier entries plus explored nodes, counted together.",
        "Process memory is the tracemalloc peak in KB during the quiet search, not the whole app.",
        "Capped runs have no path. They stay in the time and memory means and drop out of the path mean.",
        "Score is best cost / this cost. Best cost is BFS on 4-way and A* octile on 8-way. 1 is optimal.",
        "",
    ]
    for report in maps:
        if report.get("error"):
            lines.append(
                f"Map {report['index']} size {report['size']} density {report['density']:.2f} "
                f"seed start {report['base_seed']}: {report['error']}"
            )
            lines.append("")
            continue
        lines.append(
            f"Map {report['index']} size {report['size']} density {report['density']:.2f} "
            f"seed {report['seed']} start {report['start']} goal {report['goal']}"
        )
        for job in report["jobs"]:
            lines += result_lines(job)
        lines.append("")
    lines.append("Summary across maps (pooled repeats)")
    for row in summary_rows:
        lines += result_lines(row)
    text = "\n".join(lines) + "\n"
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(text)


def run_batch(protocol, log_path, on_progress=None):
    cap = int(protocol["max_expansions"])
    repeats = int(protocol["repeats"])
    jobs = []
    for move in protocol["moves"]:
        diagonal = str(move) in ("8", "8-way")
        move_name = "8" if diagonal else "4"
        for algo in protocol["algos"]:
            heur_list = protocol["heuristics"] if algo not in UNINFORMED else ["-"]
            for heur in heur_list:
                jobs.append((algo, move_name, diagonal, heur))
    pooled = {}
    maps = []
    case_number = 0
    total_maps = len(protocol["sizes"]) * len(protocol["densities"])
    for size in protocol["sizes"]:
        for density in protocol["densities"]:
            case_number += 1
            base_seed = int(protocol["seed"]) * 1000 + case_number
            if on_progress:
                on_progress(f"Batch map {case_number}/{total_maps} size {size}")
            built = build_map(int(size), float(density), base_seed)
            if built is None:
                maps.append({
                    "index": case_number,
                    "size": int(size),
                    "density": float(density),
                    "base_seed": base_seed,
                    "error": "no connected map",
                })
                continue
            grid, start, goal, used = built
            ref = {
                "4": best_cost(grid, start, goal, False, cap),
                "8": best_cost(grid, start, goal, True, cap),
            }
            report_jobs = []
            for algo, move_name, diagonal, heur in jobs:
                runs = []
                h_name = "Manhattan" if heur == "-" else heur
                for _rep in range(repeats):
                    metrics = profile_run(grid, start, goal, algo, h_name, diagonal, cap)
                    metrics["score"] = optimality(ref[move_name], metrics["cost"]) if metrics["found"] else None
                    runs.append(metrics)
                key = (algo, heur, move_name)
                pooled.setdefault(key, []).extend(runs)
                summary = aggregate(runs)
                summary.update({"algo": algo, "heur": heur, "move": move_name})
                report_jobs.append(summary)
            maps.append({
                "index": case_number,
                "size": int(size),
                "density": float(density),
                "base_seed": base_seed,
                "seed": used,
                "start": start,
                "goal": goal,
                "jobs": report_jobs,
            })
    # pool every repeat on every map for each method heur and move
    summary_rows = []
    for (algo, heur, move_name), runs in pooled.items():
        row = aggregate(runs)
        row.update({"algo": algo, "heur": heur, "move": move_name})
        summary_rows.append(row)
    write_log(log_path, protocol, maps, summary_rows)
    return summary_rows


def show_batch(rows):
    # 2nd win has a summary tbl plus min max bars for time and exps
    fig2 = plt.figure(figsize=(12, 8))
    fig2.canvas.manager.set_window_title("Batch comparison")
    ax_table = fig2.add_axes([0.04, 0.44, 0.92, 0.50])
    ax_time = fig2.add_axes([0.08, 0.20, 0.40, 0.20])
    ax_exp = fig2.add_axes([0.56, 0.20, 0.40, 0.20])
    ax_table.axis("off")
    ax_table.set_title("Mean across maps (best-worst)", fontsize=10)
    if not rows:
        ax_table.text(0.5, 0.5, "No results", ha="center")
        return fig2
    labels = []
    cells = []
    for row in rows:
        labels.append(f"{row['algo']}|{row['heur']}|{row['move']}")
        cells.append([
            row["algo"],
            row["heur"],
            row["move"],
            _fmt_opt(row["path_mean"], 1),
            f"{row['time_mean']:.2f} ({row['time_best']:.2f}-{row['time_worst']:.2f})",
            f"{row['foot_mean']:.0f} ({row['foot_best']:.0f}-{row['foot_worst']:.0f})",
            f"{row['mem_mean']:.1f} ({row['mem_best']:.1f}-{row['mem_worst']:.1f})",
            f"{row['exp_mean']:.0f}",
        ])
    table = ax_table.table(
        cellText=cells,
        colLabels=["Method", "Heur", "Move", "Path", "Time ms", "Footprint", "Mem KB", "Expanded"],
        loc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(7)
    table.scale(1, 1.15)
    x = np.arange(len(rows))
    times = np.array([row["time_mean"] for row in rows])
    time_err = np.vstack([
        np.clip(times - np.array([row["time_best"] for row in rows]), 0, None),
        np.clip(np.array([row["time_worst"] for row in rows]) - times, 0, None),
    ])
    exps = np.array([row["exp_mean"] for row in rows])
    exp_err = np.vstack([
        np.clip(exps - np.array([row["exp_best"] for row in rows]), 0, None),
        np.clip(np.array([row["exp_worst"] for row in rows]) - exps, 0, None),
    ])
    ax_time.bar(x, times, yerr=time_err, capsize=2, color="#4c78a8")
    ax_time.set_xticks(x)
    ax_time.set_xticklabels(labels, rotation=60, ha="right", fontsize=6)
    # log scale bc iddfs would flatten every other bar on a lin axis
    ax_time.set_yscale("log")
    ax_exp.set_yscale("log")
    ax_time.set_ylabel("ms")
    ax_time.set_title("Mean runtime (log), whiskers best to worst")
    ax_exp.bar(x, exps, yerr=exp_err, capsize=2, color="#f58518")
    ax_exp.set_xticks(x)
    ax_exp.set_xticklabels(labels, rotation=60, ha="right", fontsize=6)
    ax_exp.set_ylabel("nodes")
    ax_exp.set_title("Mean nodes expanded (log), whiskers best to worst")
    fig2.canvas.draw_idle()
    return fig2


# drawing
def draw_grid(ax, grid, start, goal, parents, frontier, current, path, title):
    n = len(grid)
    img = np.ones((n, n, 3))
    img[grid == 1] = COLORS["wall"]
    for key, cells in [("visited", parents), ("frontier", frontier), ("current", [current] if current else []), ("path", path), ("start", [start]), ("goal", [goal])]:
        for r, c in cells:
            img[r, c] = COLORS[key]
    ax.clear()
    ax.imshow(img, interpolation="nearest")
    ax.text(start[1], start[0], "S", ha="center", va="center", color="white", fontweight="bold")
    ax.text(goal[1], goal[0], "G", ha="center", va="center", color="white", fontweight="bold")
    ax.set_title(title)
    ax.axis("off")


def draw_tree(ax, parents, frontier, current, path, title):
    # nothing searched yet, so the right side stays blank until Run
    if not parents:
        ax.clear()
        ax.set_title(title)
        ax.axis("off")
        return
    # depth of each node - parents are always inserted before their children
    # iddfs can reparent a node so a parent may come later and each node walks up to a known ancestor
    depth = {}
    for node in parents:
        chain, cursor = [], node
        while cursor is not None and cursor not in depth:
            chain.append(cursor)
            cursor = parents[cursor]
        level = -1 if cursor is None else depth[cursor]
        for item in reversed(chain):
            level += 1
            depth[item] = level
    #spread the nodes of each level evenly left to right, centered
    levels = {}
    for node, d in depth.items():
        levels.setdefault(d, []).append(node)
    pos = {}
    for d, nodes in levels.items():
        for i, node in enumerate(nodes):
            pos[node] = (i - (len(nodes) - 1) / 2, -d)

    path_set = set(path)
    edges = [(pos[parent], pos[node]) for node, parent in parents.items() if parent is not None]
    path_edges = [(pos[parent], pos[node]) for node, parent in parents.items()
                if parent is not None and node in path_set and parent in path_set]

    ax.clear()
    ax.add_collection(LineCollection(edges, colors="#999999", linewidths=1))
    ax.add_collection(LineCollection(path_edges, colors=[COLORS["path"]], linewidths=2.5))
    colors = [COLORS["path"] if n in path_set else COLORS["current"] if n == current
            else COLORS["visited"] for n in pos]
    xs, ys = zip(*pos.values())
    ax.scatter(xs, ys, c=colors, s=max(15, min(150, 4000 / len(pos))), edgecolors="#000000", linewidths=0.5, zorder=3)
    ax.autoscale_view()
    ax.margins(0.05)
    ax.set_title(title)
    ax.axis("off")


# imshow cells are centered on integers, so the mouse lands on a cell
def cell_at(x, y, n):
    if x is None or y is None:
        return None
    r, c = int(round(y)), int(round(x))
    if not (0 <= r < n and 0 <= c < n):
        return None
    return (r, c)


def paint_cell(grid, start, goal, cell, brush):
    # skip S and G so a wall stroke cannot cover the markers
    if cell == start or cell == goal:
        return False
    grid[cell] = brush
    return True


def move_marker(grid, start, goal, which, cell):
    # only an open cell, and not on top of the other marker
    other = goal if which == "S" else start
    if cell == other or grid[cell] != 0:
        return start, goal, False
    if which == "S":
        return cell, goal, True
    return start, cell, True


def check_edits():
    grid = np.array([[0, 1], [0, 0]])
    start, goal = (0, 0), (1, 1)
    assert paint_cell(grid, start, goal, (0, 1), 0) and grid[0, 1] == 0
    grid[0, 1] = 0
    assert paint_cell(grid, start, goal, (0, 1), 1) and grid[0, 1] == 1
    assert not paint_cell(grid, start, goal, start, 1) and grid[0, 0] == 0
    moved, _, ok = move_marker(grid, start, goal, "S", (1, 0))
    assert ok and moved == (1, 0)
    _, _, ok = move_marker(grid, start, goal, "S", goal)
    assert not ok
    _, _, ok = move_marker(grid, start, goal, "S", (0, 1))
    assert not ok
    assert cell_at(0.1, 1.2, 2) == (1, 0)
    assert cell_at(None, 0, 2) is None
    assert cell_at(5, 0, 2) is None


def check_search():
    # same seed rebuilds the same maze s and g
    one, two = build_map(8, 0.2, SEED_ID), build_map(8, 0.2, SEED_ID)
    assert np.array_equal(one[0], two[0]) and one[1:] == two[1:]

    # on an open grid every method must reach g
    grid = np.zeros((5, 5), dtype=int)
    start, goal = (0, 0), (4, 4)
    bfs = profile_run(grid, start, goal, "BFS", "Manhattan", False, cap=10000)
    ids = profile_run(grid, start, goal, "IDDFS", "Manhattan", False, cap=10000)
    astar = profile_run(grid, start, goal, "A*", "Euclidean", False, cap=10000)
    eight = profile_run(grid, start, goal, "A*", "Octile", True, cap=10000)
    assert bfs["found"] and ids["found"] and astar["found"] and eight["found"]
    assert bfs["length"] == manhattan(start, goal)
    assert ids["length"] == bfs["length"]
    assert abs(astar["cost"] - bfs["cost"]) < 1e-6
    assert eight["cost"] <= bfs["cost"] + 1e-6
    assert abs(eight["cost"] - 4 * SQRT2) < 1e-6


# one screen: maze on the left, search tree on the right
def main():
    check_edits()
    check_search()
    # controls sit under the plots so nothing is typed in the terminal
    fig, (ax_map, ax_tree) = plt.subplots(1, 2, figsize=(13, 8.5))
    fig.subplots_adjust(left=0.04, right=0.98, top=0.86, bottom=0.36, wspace=0.14)
    size_slider = Slider(fig.add_axes([0.16, 0.28, 0.28, 0.025]), "Size", 5, 30, valinit=15, valstep=1)
    ratio_slider = Slider(fig.add_axes([0.16, 0.23, 0.28, 0.025]), "Walls %", 0, 90, valinit=25, valstep=1)
    delay_slider = Slider(fig.add_axes([0.16, 0.18, 0.28, 0.025]), "Delay", 0, 0.5, valinit=0.05, valstep=0.01)
    seed_box = TextBox(fig.add_axes([0.16, 0.07, 0.12, 0.05]), "Seed", initial=str(SEED_ID))
    script_box = TextBox(fig.add_axes([0.36, 0.07, 0.14, 0.05]), "Script", initial="protocol.json")
    radio = RadioButtons(fig.add_axes([0.52, 0.04, 0.11, 0.28]), ALGOS)
    heur_radio = RadioButtons(fig.add_axes([0.64, 0.10, 0.11, 0.18]), HEURISTICS)
    move_radio = RadioButtons(fig.add_axes([0.76, 0.14, 0.10, 0.14]), ("4-way", "8-way"))
    for group in (radio, heur_radio, move_radio):
        for lab in group.labels:
            lab.set_fontsize(8)
    new_button = Button(fig.add_axes([0.88, 0.28, 0.10, 0.045]), "New maze")
    run_button = Button(fig.add_axes([0.88, 0.23, 0.10, 0.045]), "Run")
    stop_button = Button(fig.add_axes([0.88, 0.18, 0.10, 0.045]), "Stop")
    step_button = Button(fig.add_axes([0.88, 0.13, 0.10, 0.045]), "Step")
    restart_button = Button(fig.add_axes([0.88, 0.08, 0.10, 0.045]), "Restart")
    batch_button = Button(fig.add_axes([0.88, 0.03, 0.10, 0.045]), "Batch")
    for btn in (new_button, run_button, stop_button, step_button, restart_button, batch_button):
        btn.label.set_fontsize(8)

    # drag S or G onto an open cell; drag any other cell to paint or erase walls
    box = {
        "grid": None, "start": None, "goal": None, "busy": False,
        "stop": False, "step_mode": False, "advance": False, "restart": False,
    }
    drag = {"mode": None, "brush": None, "origin": None, "last": None}

    def seed_caption():
        try:
            value = parse_seed(seed_box.text)
        except ValueError:
            return "Seed invalid"
        if value is None:
            return "Seed none"
        return f"Seed {value}"

    def show_seed(extra=""):
        caption = seed_caption()
        fig.canvas.manager.set_window_title(f"Maze and search tree | {caption}")
        fig.suptitle(caption + extra, fontsize=8)

    def draw_maze(title, parents=None, frontier=None, current=None, path=None):
        draw_grid(ax_map, box["grid"], box["start"], box["goal"],
                  {} if parents is None else parents,
                  [] if frontier is None else frontier,
                  current, [] if path is None else path, title)
        fig.canvas.draw_idle()

    def show_walls(grid, title):
        # not enough open cells for S and G, so just show the walls
        ax_map.clear()
        img = np.ones((len(grid), len(grid), 3))
        img[grid == 1] = COLORS["wall"]
        ax_map.imshow(img, interpolation="nearest")
        ax_map.set_title(title)
        ax_map.axis("off")
        draw_tree(ax_tree, {}, [], None, [], "Search tree")
        fig.canvas.draw_idle()

    def flash(title):
        if box["start"] is None:
            ax_map.set_title(title)
            fig.canvas.draw_idle()
            plt.pause(0.001)
            return
        draw_maze(title)
        plt.pause(0.001)

    def new_maze(_event=None):
        if box["busy"]:
            return
        try:
            seed_value = parse_seed(seed_box.text)
        except ValueError:
            if box["start"] is not None:
                draw_maze("Seed must be a number or 'none'")
            else:
                ax_map.set_title("Seed must be a number or 'none'")
                fig.canvas.draw_idle()
            return
        rng = make_rng(seed_value)
        fresh = make_grid(int(size_slider.val), float(ratio_slider.val) / 100.0, rng)
        try:
            start = pick_cell(fresh, "random", rng)
            goal = pick_cell(fresh, "random", rng, avoid=start)
        except IndexError:
            box["grid"], box["start"], box["goal"] = fresh, None, None
            show_walls(fresh, "Need at least two open cells")
            show_seed()
            return
        box["grid"], box["start"], box["goal"] = fresh, start, goal
        draw_tree(ax_tree, {}, [], None, [], "Search tree")
        draw_maze("Drag S or G, or drag a wall")
        show_seed()

    def on_run(_event=None):
        if box["start"] is None:
            return
        if box["busy"]:
            # run during a step lets the srch keep going
            box["step_mode"] = False
            box["advance"] = True
            box["stop"] = False
            return
        box["step_mode"] = False
        run_search()

    def run_search():
        if box["start"] is None or box["busy"]:
            return
        box["busy"] = True
        box["stop"] = False
        box["restart"] = False
        box["advance"] = False
        try:
            algo = radio.value_selected
            heuristic = heur_radio.value_selected
            diagonal = move_radio.value_selected == "8-way"
            delay = float(delay_slider.val)
            move_name = "8" if diagonal else "4"
            params = {
                "size": len(box["grid"]),
                "ratio": float(ratio_slider.val) / 100.0,
                "seed": seed_box.text.strip() or "none",
                "algo": algo,
                "start": f"{box['start'][0]},{box['start'][1]}",
                "goal": f"{box['goal'][0]},{box['goal'][1]}",
                "delay": delay,
                "heuristic": heuristic,
                "movement": move_name,
            }
            with open("params.json", "w", encoding="utf-8") as handle:
                json.dump(params, handle, indent=2)
            print(f"{algo} | start={box['start']} goal={box['goal']} move={move_name} h={heuristic}")
            flash(f"Profiling {algo}...")
            metrics = profile_run(box["grid"], box["start"], box["goal"], algo, heuristic, diagonal, DEFAULT_CAP)
            # score compares this path cost to the known best for this move mode
            best = best_cost(box["grid"], box["start"], box["goal"], diagonal, DEFAULT_CAP)
            score = optimality(best, metrics["cost"])
            head, tail = metrics_text(metrics, score, algo, heuristic, diagonal)
            show_seed("\n" + head + "\n" + tail)
            print(head)
            print(tail)
            if not plt.fignum_exists(fig.number):
                return
            # shortcut: the search loop blocks the window until the path is drawn
            # drawn pass and stop and step are read while plt pause runs the win
            anim = empty_stats()
            path, parents = [], {}
            live = f"{algo} {move_name}-way"
            if algo in ("Greedy", "A*"):
                live += f" {heuristic}"
            else:
                live += " | heuristic ignored"
            for current, parents, frontier in search(
                box["grid"], box["start"], box["goal"], algo, heuristic, diagonal, anim, DEFAULT_CAP, watch=True
            ):
                if not plt.fignum_exists(fig.number):
                    return                      # a window was closed mid-search
                if box["stop"] or box["restart"]:
                    break
                title = f"{live} | expanded: {len(parents)} | frontier: {len(frontier)}"
                if anim["depth_limit"] is not None:
                    title += f" | depth limit {anim['depth_limit']}"
                draw_grid(ax_map, box["grid"], box["start"], box["goal"], parents, frontier, current, path, title)
                draw_tree(ax_tree, parents, frontier, current, path, title)
                if box["step_mode"]:
                    box["advance"] = False
                    while not box["advance"] and not box["stop"] and not box["restart"]:
                        plt.pause(0.05)
                        if not plt.fignum_exists(fig.number):
                            return
                else:
                    plt.pause(max(delay, 0.001))
                if box["stop"] or box["restart"]:
                    break
            if not plt.fignum_exists(fig.number):
                return
            # Final frame: highlight the path on both sides (if there is one)
            if box["restart"]:
                result = "Restarting"
            elif box["goal"] in parents:
                path = get_path(parents, box["goal"])
                result = f"Goal found! Path length: {len(path) - 1} | States expanded: {anim['expanded']}"
            elif box["stop"]:
                result = "Stopped"
            elif anim["capped"]:
                result = f"Capped before a path | states this pass: {len(parents)}"
            else:
                result = f"No path exists | States expanded: {anim['expanded']}"
            print(result)
            draw_grid(ax_map, box["grid"], box["start"], box["goal"], parents, [], None, path, result)
            draw_tree(ax_tree, parents, [], None, path, result)
            show_seed("\n" + head + "\n" + tail)
            plt.pause(0.001)
        finally:
            again = box["restart"]
            box["busy"] = False
            box["restart"] = False
            box["advance"] = False
            if again and plt.fignum_exists(fig.number):
                run_search()

    def on_stop(_event=None):
        box["stop"] = True
        box["advance"] = True

    def on_step(_event=None):
        if box["start"] is None:
            return
        if box["busy"]:
            box["step_mode"] = True
            box["advance"] = True
            return
        box["step_mode"] = True
        run_search()

    def on_restart(_event=None):
        if box["start"] is None:
            return
        if box["busy"]:
            box["restart"] = True
            box["advance"] = True
            return
        run_search()

    def on_batch(_event=None):
        if box["busy"]:
            return
        box["busy"] = True
        try:
            path = script_box.text.strip() or "protocol.json"
            try:
                protocol = load_protocol(path)
            except OSError as exc:
                print(f"Script load failed: {exc}")  # full detail stays in the console
                flash("Script not found or unreadable")
                return
            except ValueError as exc:  # bad json and bad protocol vals both land here
                flash(f"Script error: {exc}")
                return
            folder = os.path.dirname(os.path.abspath(path))
            log_path = os.path.join(folder, "batch_log.txt")
            print(f"Batch started. Log will be {log_path}")

            def on_progress(message):
                print(message)
                flash(message)

            rows = run_batch(protocol, log_path, on_progress)
            print(f"Batch done. Wrote {log_path}")
            fig.ui["batch_fig"] = show_batch(rows)
            fig.ui["batch_fig"].show()
            flash("Batch done. See the comparison window and batch_log.txt")
        finally:
            box["busy"] = False

    def on_press(event):
        if box["busy"] or event.inaxes is not ax_map or box["start"] is None:
            return
        cell = cell_at(event.xdata, event.ydata, len(box["grid"]))
        if cell is None:
            return
        drag["last"] = cell
        draw_tree(ax_tree, {}, [], None, [], "Search tree")
        if cell == box["start"] or cell == box["goal"]:
            drag["mode"] = "S" if cell == box["start"] else "G"
            drag["origin"] = cell
            draw_maze("Drag S or G onto an open cell")
            return
        drag["mode"] = "paint"
        drag["brush"] = 0 if box["grid"][cell] == 1 else 1
        paint_cell(box["grid"], box["start"], box["goal"], cell, drag["brush"])
        draw_maze("Drag to paint or erase walls")

    def on_motion(event):
        if box["busy"] or drag["mode"] is None or event.inaxes is not ax_map:
            return
        cell = cell_at(event.xdata, event.ydata, len(box["grid"]))
        if cell is None or cell == drag["last"]:
            return
        drag["last"] = cell
        if drag["mode"] == "paint":
            if paint_cell(box["grid"], box["start"], box["goal"], cell, drag["brush"]):
                draw_maze("Drag to paint or erase walls")
            return
        start, goal, ok = move_marker(box["grid"], box["start"], box["goal"], drag["mode"], cell)
        if ok:
            box["start"], box["goal"] = start, goal
            draw_maze("Drag S or G onto an open cell")

    def on_release(event):
        mode, origin = drag["mode"], drag["origin"]
        drag["mode"] = drag["last"] = None
        if mode not in ("S", "G"):
            return
        # back to where the drag started, then land only if this cell is allowed
        if mode == "S":
            box["start"] = origin
        else:
            box["goal"] = origin
        cell = cell_at(event.xdata, event.ydata, len(box["grid"])) if event.inaxes is ax_map else None
        if cell is not None:
            start, goal, ok = move_marker(box["grid"], box["start"], box["goal"], mode, cell)
            if ok:
                box["start"], box["goal"] = start, goal
        draw_maze("Drag S or G, or drag a wall")

    new_button.on_clicked(new_maze)
    run_button.on_clicked(on_run)
    stop_button.on_clicked(on_stop)
    step_button.on_clicked(on_step)
    restart_button.on_clicked(on_restart)
    batch_button.on_clicked(on_batch)
    fig.canvas.mpl_connect("button_press_event", on_press)
    fig.canvas.mpl_connect("motion_notify_event", on_motion)
    fig.canvas.mpl_connect("button_release_event", on_release)
    # keep the widgets alive for as long as the window is open
    fig.ui = {
        "size": size_slider, "ratio": ratio_slider, "delay": delay_slider,
        "seed": seed_box, "script": script_box, "algo": radio, "heur": heur_radio, "move": move_radio,
        "new": new_button, "run": run_button, "stop": stop_button, "step": step_button,
        "restart": restart_button, "batch": batch_button,
        "press": on_press, "motion": on_motion, "release": on_release,
        "box": box, "map": ax_map,
    }
    new_maze()
    plt.show()


if __name__ == "__main__":
    main()

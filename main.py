import json
import random
from collections import deque

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.widgets import Button, RadioButtons, Slider, TextBox

MOVES = [(-1,0), (1,0), (0,-1), (0,1)] # N,S,W,E as (row,col) changes
COLORS = {"wall": (0.1, 0.1, 0.1), "open": (1,1,1), "visited": (0.68,0.85,0.9), "frontier": (1,0.9,0.4), "current": (1,0.5,0), "start": (0.2,0.7,0.2), "goal": (0.85, 0.15, 0.15), "path": (0.6,0.2,0.8)}

# grid generation 0 = open, 1 = wall
def make_grid(size, ratio):
    return np.array([[1 if random.random() < ratio else 0 for _ in range(size)] 
                    for _ in range(size)])

def pick_cell(grid,text,avoid=None):
    #random picks any open cell; row,col uses that cell (cleared if it was a wall)
    n = len(grid)
    if text.lower() == "random":
        options = [(r,c) for r in range(n) for c in range (n)
                    if grid[r, c] == 0 and (r,c) != avoid]
        return random.choice(options)
    r, c = (int(x) for x in text.split(","))
    if not (0 <= r < n and 0 <= c < n):
        raise ValueError("cell is outside the grid")
    grid[r, c] = 0
    return (r,c)

# agent perception: only sees open cells n/s/w/e
def neighbors(grid, pos):
    r, c = pos
    n = len(grid)
    return [(r + dr, c + dc) for dr, dc in MOVES
            if 0 <= r + dr < n and 0 <= c + dc < n and grid[r + dr, c + dc] == 0]

# search bfs and dfs differ only in which end to pop from
def search(grid, start, goal, algo):
    #generator yields after every expansion so the drawing code can upddate
    frontier = deque([(start, None)]) #entries are (node, parent)
    parents = {} #expand nodes -> pparent = the serach tree

    while frontier:
        node, parent = frontier.popleft() if algo == "BFS" else frontier.pop()
        if node in parents: #already expanded - a node can be queued twice
            continue
        parents[node] = parent
        yield node, parents, [n for n, _ in frontier if n not in parents]
        if node == goal:
            return
        for nb in neighbors(grid, node):
            if nb not in parents:
                frontier.append((nb, node))

def get_path(parents, goal):
    path, node = [], goal
    while node is not None:
        path.append(node)
        node = parents[node]
    return path[::-1]

# drawing
def draw_grid(ax, grid, start, goal, parents, frontier, current, path, title):
    n = len(grid)
    img = np.ones((n,n,3))
    img[grid == 1] = COLORS["wall"]
    for key, cells in [("visited", parents), ("frontier", frontier), ("current", [current] if current else[]), ("path", path), ("start", [start]), ("goal", [goal])]:
        for r, c in cells:
            img[r,c] = COLORS[key]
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
    depth = {}
    for node, parent in parents.items():
        depth[node] = 0 if parent is None else depth[parent] + 1
    #spread the nodes of each level evenly left to right, centered
    levels = {}
    for node, d in depth.items():
        levels.setdefault(d, []).append(node)
    pos={}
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
    ax.scatter(xs, ys, c=colors, s=max(15, min(150, 4000 / len(pos))), edgecolors="#333333", linewidths=0.5, zorder=3)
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

# one screen: maze on the left, search tree on the right
def main():
    check_edits()
    # controls sit under the plots so nothing is typed in the terminal
    fig, (ax_map, ax_tree) = plt.subplots(1, 2, figsize=(12, 7))
    fig.subplots_adjust(left=0.05, right=0.98, top=0.90, bottom=0.28, wspace=0.16)
    fig.canvas.manager.set_window_title("Maze and search tree")
    size_slider = Slider(fig.add_axes([0.16, 0.18, 0.30, 0.03]), "Size", 5, 30, valinit=15, valstep=1)
    ratio_slider = Slider(fig.add_axes([0.16, 0.12, 0.30, 0.03]), "Walls", 0, 0.9, valinit=0.25, valstep=0.05)
    delay_slider = Slider(fig.add_axes([0.16, 0.06, 0.30, 0.03]), "Delay", 0, 0.5, valinit=0.05, valstep=0.01)
    seed_box = TextBox(fig.add_axes([0.54, 0.15, 0.12, 0.06]), "Seed", initial="none")
    radio = RadioButtons(fig.add_axes([0.70, 0.05, 0.10, 0.16]), ("BFS", "DFS"))
    new_button = Button(fig.add_axes([0.84, 0.14, 0.13, 0.07]), "New maze")
    run_button = Button(fig.add_axes([0.84, 0.04, 0.13, 0.07]), "Run")

    # drag S or G onto an open cell; drag any other cell to paint or erase walls
    box = {"grid": None, "start": None, "goal": None, "busy": False}
    drag = {"mode": None, "brush": None, "origin": None, "last": None}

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

    def new_maze(_event=None):
        if box["busy"]:
            return
        seed = seed_box.text.strip()
        if seed.lower() != "none" and seed != "":
            try:
                random.seed(int(seed))
            except ValueError:
                if box["start"] is not None:
                    draw_maze("Seed must be a number or 'none'")
                return
        fresh = make_grid(int(size_slider.val), float(ratio_slider.val))
        try:
            start = pick_cell(fresh, "random")
            goal = pick_cell(fresh, "random", avoid=start)
        except IndexError:
            box["grid"], box["start"], box["goal"] = fresh, None, None
            show_walls(fresh, "Need at least two open cells")
            return
        box["grid"], box["start"], box["goal"] = fresh, start, goal
        draw_tree(ax_tree, {}, [], None, [], "Search tree")
        draw_maze("Drag S or G, or drag a wall")

    def run_search(_event=None):
        if box["busy"] or box["start"] is None:
            return
        box["busy"] = True
        try:
            algo = radio.value_selected
            delay = float(delay_slider.val)
            params = {
                "size": len(box["grid"]),
                "ratio": float(ratio_slider.val),
                "seed": seed_box.text.strip() or "none",
                "algo": algo,
                "start": f"{box['start'][0]},{box['start'][1]}",
                "goal": f"{box['goal'][0]},{box['goal'][1]}",
                "delay": delay,
            }
            with open("params.json", "w") as f:
                json.dump(params, f, indent=2)
            print(f"{algo} | start={box['start']} goal={box['goal']}")
            path, parents = [], {}
            # shortcut: the search loop blocks the window until the path is drawn
            for current, parents, frontier in search(box["grid"], box["start"], box["goal"], algo):
                if not plt.fignum_exists(fig.number):
                    return                      # a window was closed mid-search
                title = f"{algo} | expanded: {len(parents)} | frontier: {len(frontier)}"
                draw_grid(ax_map, box["grid"], box["start"], box["goal"], parents, frontier, current, path, title)
                draw_tree(ax_tree, parents, frontier, current, path, title)
                plt.pause(max(delay, 0.001))
            if not plt.fignum_exists(fig.number):
                return
            # Final frame: highlight the path on both sides (if there is one)
            if box["goal"] in parents:
                path = get_path(parents, box["goal"])
                result = f"Goal found! Path length: {len(path) - 1} | States expanded: {len(parents)}"
            else:
                result = f"No path exists | States expanded: {len(parents)}"
            print(result)
            draw_grid(ax_map, box["grid"], box["start"], box["goal"], parents, [], None, path, result)
            draw_tree(ax_tree, parents, [], None, path, result)
            plt.pause(0.001)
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
    run_button.on_clicked(run_search)
    fig.canvas.mpl_connect("button_press_event", on_press)
    fig.canvas.mpl_connect("motion_notify_event", on_motion)
    fig.canvas.mpl_connect("button_release_event", on_release)
    # keep the widgets alive for as long as the window is open
    fig.ui = {"size": size_slider, "ratio": ratio_slider, "delay": delay_slider,
              "new": new_maze, "run": run_search, "press": on_press, "motion": on_motion,
              "release": on_release, "box": box, "map": ax_map}
    new_maze()
    plt.show()


if __name__ == "__main__":
    main()
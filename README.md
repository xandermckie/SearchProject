# Search Project: Pathfinding on Random Grids

A Python program that builds random square mazes and compares search algorithms on them. You can watch one algorithm at a time search a maze, or run a batch that measures all of them under the same conditions.

<p align="center">
  <img src="docs/media/demo.gif" alt="BFS, DFS and A* each solving the same maze, with the search tree growing on the right" width="820">
</p>

The clip runs BFS, DFS, and A* on the same 18x18 maze. The left panel is the maze and the right panel is the search tree. All three find the goal, but they do not work equally hard:

| Algorithm | Path length | Cells expanded |
| --- | --- | --- |
| BFS | 9 | 85 |
| DFS | 83 | 123 |
| A* (Manhattan) | 9 | **19** |

A* finds the same shortest path as BFS and looks at less than a quarter of the cells.

## Quick start

```bash
git clone https://github.com/xandermckie/SearchProject.git
cd SearchProject
pip install matplotlib numpy
python main.py
```

Pick an algorithm, press **Run**, then drag **S**, **G**, or the walls and run it again.

| BFS floods outward | A* heads for the goal |
| --- | --- |
| ![BFS floods outward](docs/media/bfs.png) | ![A* heads for the goal](docs/media/astar.png) |

## Demo video

The full six-minute walkthrough, with narration: [demo-part-b.mp4](demo-part-b.mp4)

## Files

| File | What it is |
| --- | --- |
| `main.py` | The whole program: maze generation, the five search algorithms, the interactive window, and the batch runner. |
| `protocol.json` | The batch experiment settings: map sizes, wall densities, repeats, algorithms, heuristics, and movement modes. |
| `params.json` | The settings from the last single-search run. The program rewrites this file each time you run a search. |
| `demo-part-b.mp4` | A screen recording of the program. |
| `docs/media/` | The images on this page. |

## Requirements

- Python 3
- `matplotlib` and `numpy`

```bash
pip install matplotlib numpy
```

## Running it

```bash
python main.py
```

This opens one window with two panels. The left panel shows the maze. The right panel shows the search tree as it grows.

### Controls

- **Size** sets the grid width and height, from 5 to 30.
- **Walls %** sets how many cells are walls, from 0 to 90.
- **Delay** sets how long each search step pauses, so you can follow it.
- **Seed** controls the random maze. The same seed always gives the same maze. Type `none` for a different maze each time.
- **Algorithm** picks BFS, DFS, IDDFS, Greedy, or A*.
- **Heuristic** picks Manhattan, Euclidean, or Octile. Only Greedy and A* use it. BFS, DFS, and IDDFS ignore it.
- **4-way / 8-way** sets whether the agent can move only up, down, left, and right, or also diagonally.
- **New maze** builds a new maze from the current settings.
- **Run / Stop / Step / Restart** control the search.
- **Batch** runs the experiment described in the script box, which defaults to `protocol.json`.

You can drag the **S** (start) and **G** (goal) markers to other open cells. You can also drag across the grid to paint or erase walls.

## The algorithms

Each algorithm answers the same question: how do I get from the start cell to the goal cell?

- **BFS (breadth-first search)** checks cells in rings, one step away, then two steps away, and so on. Like searching a building one floor at a time, it always finds the shortest path when every step costs the same.
- **DFS (depth-first search)** follows one hallway as far as it goes before backing up. Like exploring a maze by always taking the first turn you see, it can find a path quickly, but the path is often long.
- **IDDFS (iterative deepening DFS)** runs DFS again and again with a larger depth limit each time. It uses little memory like DFS and still finds the shortest path like BFS.
- **Greedy best-first** always expands the cell that looks closest to the goal, using the heuristic. It is fast, but it can walk into dead ends, like a driver who always heads straight for the destination even when the road turns away.
- **A\*** combines the two ideas. It uses the cost so far plus the heuristic estimate, so it heads toward the goal while still checking the cost of each route. It finds a shortest path when the heuristic never overestimates the remaining distance.

### Heuristics

A heuristic is a guess at how far a cell is from the goal. The three options match the two movement modes:

- **Manhattan** counts blocks, like walking a city grid. It is exact for 4-way movement.
- **Euclidean** is the straight-line distance, like a bird flying over the map.
- **Octile** is the cheapest distance when diagonal steps cost about 1.41 and straight steps cost 1. It is exact for 8-way movement.

## Running the batch experiment

Click **Batch** to run every combination in `protocol.json`. For each map, the program:

1. Builds a random maze of the given size and wall density, using a seed that is fixed by the protocol.
2. Runs every algorithm, heuristic, and movement mode on that same map, repeated several times.
3. Records time, memory, path length, path cost, and how many cells each search looked at.

Results go to `batch_log.txt`, saved in the same folder as the protocol file. The log shows each map's results and a summary pooled across all maps.

The protocol's `note` explains the design. Size mostly changes how long the path is. Wall density mostly changes how many open neighbors each cell has, which controls how much the search branches.

Searches that reach the expansion limit (`max_expansions`, default 100000) are marked as capped. Their time and memory still count, but they are left out of the path length average.

## Self-checks

Every run starts with two sets of checks:

- `check_edits()` tests that painting walls and moving S and G work correctly.
- `check_search()` tests that the same seed always builds the same maze, that every algorithm finds a path on an open grid, that the 8-way cost matches the expected value, and that the summary averages handle capped runs correctly.

If a check fails, the program stops with an error before opening the window.

_Last updated December 2026._

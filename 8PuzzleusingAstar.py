import numpy as np
from queue import PriorityQueue

print("Enter initial state (3 rows, use 0 for blank):")
start = np.array([list(map(int, input().split())) for _ in range(3)])
print("Enter goal state (3 rows, use 0 for blank):")
goal = np.array([list(map(int, input().split())) for _ in range(3)])

def h(state):
    return np.count_nonzero(state != goal)

def get_moves(state):
    moves = []
    r, c = np.argwhere(state == 0)[0]
    for dr, dc in [(0, -1), (0, 1), (-1, 0), (1, 0)]:
        nr, nc = r + dr, c + dc
        if 0 <= nr < 3 and 0 <= nc < 3:
            new = state.copy()
            new[r][c], new[nr][nc] = new[nr][nc], new[r][c]
            moves.append(new)
    return moves

def solve():
    open_list = PriorityQueue()
    open_list.put((h(start), 0, [start]))
    closed = set()
    count = 0
    while not open_list.empty():
        f, _, path = open_list.get()
        state = path[-1]
        if np.array_equal(state, goal):
            return path
        for move in get_moves(state):
            if str(move) not in closed:
                closed.add(str(move))
                count += 1
                g = len(path)
                open_list.put((g + h(move), count, path + [move]))
    return None

path = solve()
if path:
    for state in path:
        print(state)
    print("no of moves:", len(path) - 1)
else:
    print("No solution found.")
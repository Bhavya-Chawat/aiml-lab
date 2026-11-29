import math

INF = float('inf')

def minimax(node, depth, alpha, beta, maximizing):
    if depth == 0:
        return values[node]
    best = -INF if maximizing else INF
    for child in (node * 2, node * 2 + 1):
        eva = minimax(child, depth - 1, alpha, beta, not maximizing)
        if maximizing:
            best = max(best, eva)
            alpha = max(alpha, best)
        else:
            best = min(best, eva)
            beta = min(beta, best)
        if beta <= alpha:
            break
    return best

values = list(map(int, input("Enter leaf values separated by spaces: ").split()))
depth = int(math.log2(len(values)))
print("Evaluated Value:", minimax(0, depth, -INF, INF, True))
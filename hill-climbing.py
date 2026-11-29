func_str = input("Enter f(x), e.g. -(x-2)**2 + 4: ")

def f(x):
    return eval(func_str)

x = float(input("Enter starting value of x: "))
step = 0.01
max_iter = 10000

for _ in range(max_iter):
    neighbors = [x + step, x - step]
    best = max(neighbors, key=f)
    if f(best) > f(x):
        x = best
    else:
        break

print("x =", x)
print("f(x) =", f(x))

"""
Alternative implementation of hill climbing:
for _ in range(max_iter):
    right = f(x + step)      # neighbour on the right
    left = f(x - step)       # neighbour on the left

    if right > f(x) and right >= left:
        x += step            # move right
    elif left > f(x) and left > right:
        x -= step            # move left
    else:
        break                # no better neighbour → stop
"""
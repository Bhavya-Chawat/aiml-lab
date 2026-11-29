board = [[' ' for _ in range(3)] for _ in range(3)]

def print_board():
    for row in board:
        print(' | '.join(row))
        print('-' * 9)

def winner():
    lines = board + [list(col) for col in zip(*board)]
    lines.append([board[0][0], board[1][1], board[2][2]])
    lines.append([board[0][2], board[1][1], board[2][0]])
    for line in lines:
        if line[0] != ' ' and line.count(line[0]) == 3:
            return line[0]
    return None

def is_draw():
    for row in board:
        if ' ' in row:
            return False
    return True

def dfs(player):
    w = winner()
    if w == 'X':
        return 1, None
    if w == 'O':
        return -1, None
    if is_draw():
        return 0, None

    best_score = -2 if player == 'X' else 2
    best_move = None
    for i in range(3):
        for j in range(3):
            if board[i][j] == ' ':
                board[i][j] = player
                score, _ = dfs('O' if player == 'X' else 'X')
                board[i][j] = ' '
                if (player == 'X' and score > best_score) or (player == 'O' and score < best_score):
                    best_score = score
                    best_move = (i, j)
    return best_score, best_move

player = 'X'
while True:
    print_board()
    w = winner()
    if w:
        print("Player", w, "wins!")
        break
    if is_draw():
        print("It's a draw!")
        break

    if player == 'X':
        print("AI is making a move...")
        score, (i, j) = dfs('X')
        board[i][j] = 'X'
    else:
        while True:
            try:
                i = int(input("Enter row (0-2): "))
                j = int(input("Enter column (0-2): "))
                if 0 <= i < 3 and 0 <= j < 3 and board[i][j] == ' ':
                    board[i][j] = 'O'
                    break
                print("Invalid move. Try again.")
            except ValueError:
                print("Enter numbers only.")
    player = 'O' if player == 'X' else 'X'
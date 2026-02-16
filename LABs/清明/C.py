N = int (input ())

ans = [0] * ( (N + 10) ** 2)
x = [0] * (N * N + 10)
y = [0] * (N * N + 10)

ans[(N + 1) // 2] = 1
x[1] = 1
y[1] = (N + 1) // 2

for i in range (2, N * N + 1) :
    if x[i - 1] == 1 and y[i - 1] != N: #若 (K−1) 在第一行但不在最后一列
        x[i] = N   #将 K 填在最后一行，(K−1) 所在列的右一列；
        y[i] = y[i - 1] + 1
    elif y[i - 1] == N and x[i - 1] != 1:   #若 (K−1) 在最后一列但不在第一行
        y[i] = 1    #K 填在第一列，(K−1) 所在行的上一行；
        x[i] = x[i - 1] - 1
    elif x[i - 1] ==1 and y[i - 1] == N:#若 (K−1) 在第一行最后一列
        #K 填在 (K−1) 的正下方
        x[i] = x[i - 1] + 1
        y[i] = y[i - 1]
    elif ans[(x[i - 1] - 1 - 1) * N + y[i - 1] + 1] == 0: #如果 (K−1) 的右上方还未填数，
        #则将 K 填在 (K−1) 的右上方
        x[i] = x[i - 1] - 1
        y[i] = y[i - 1] + 1
    else:
        x[i] = x[i - 1] + 1
        y[i] = y[i - 1]

    ans[(x[i] - 1)* N + y[i]] = i
    # print(i, x[i], y[i],(x[i] - 1) * N + y[i])

for i in range (1, N * N + 1):
    print(ans[i], end=" ")
    if i % N == 0:
        print()
M = 100010
ans = 0 
num = [0] * M
pr = []

for i in range(2, M):
    if i == 100003:
        continue
    if num[i] == 0:
        pr += [i]
        for j in range(1, int(M / i) + 1):
            k = i * j
            if k < M:
                num[i * j] = 1

L = int(input())
if L == 1:
    print("0")
else :
    i = 0

    while i < len(pr) and L >= pr[i]:
        print(pr[i])
        L -= pr[i]
        ans += 1
        i += 1

    print(ans)
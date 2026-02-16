n = int(input ())

a = [[0 for i in range (n + 3)] for i in range (n + 3)]

a[1][1] = 1
print(a[1][1])
for i in range (2, n + 1):
    a[i][1] = a[i][i] = 1
    print (a[i][1],end= ' ')
    for j in range (2, i):
        a[i][j] = a[i - 1][j - 1] + a[i - 1][j]
        print (a[i][j],end=' ')
    print(a[i][i])

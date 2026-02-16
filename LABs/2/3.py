nums = {25, 18, 91, 365, 12, 78, 59}
# multiplier_of_3 = [n for n in nums if n % 3 == 0]     列表
# print(multiplier_of_3)
l = list()
for n in nums:
    if n % 3 == 0 :
        l.append(n)
print(l)
# square_of_odds = {n*n for n in nums if n % 2 == 1}    集合
# print(square_of_odds)
ss = set()
for n in nums :
    if n % 2 == 1 :
        ss.add(n * n)
print(ss)
s = [25, 18, 91, 365, 12, 78, 59, 18, 91]             
# sr = {n:n%3 for n in set(s)}                          字典
# print(sr)
sr = dict()
for i in range (0, len(s)) :
    sr[s[i]] = s[i] % 3
print(sr)
# tr = {n:r for (n,r) in sr.items() if r==0}            字典
# print(tr)
tr = dict()
for i in range (0, len(sr)) :
    if sr[s[i]] == 0 :
        tr[s[i]] = sr[s[i]]
print(tr)
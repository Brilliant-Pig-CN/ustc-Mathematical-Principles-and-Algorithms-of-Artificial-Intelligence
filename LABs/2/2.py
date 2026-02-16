n = int(input())
s = str(input())

if n < -15 :
    print("Error!")
else :
    ans = ""
    for i in range (0, len(s)) :
        ch = chr(ord(s[i]) + n)
        ans += ch
    print(ans)
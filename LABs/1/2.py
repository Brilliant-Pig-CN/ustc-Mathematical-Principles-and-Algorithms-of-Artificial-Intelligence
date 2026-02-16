from math import *
a = 3
b = 6
c = 7
d = acos((b**2 + c**2 - a**2)/(2 * b * c)) / pi * 180
e = acos((a**2 + c**2 - b**2)/(2 * a * c)) / pi * 180
f = acos((a**2 + b**2 - c**2)/(2 * a * b)) / pi * 180
print(d, e, f)
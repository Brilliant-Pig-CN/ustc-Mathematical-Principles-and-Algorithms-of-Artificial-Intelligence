def gcd(a, b):  
    while a != b:
        if a > b:
            a -= b
        else:
            b -= a
    return a

class Rational:
    def __init__(self, n=0, d=1):  
        _nu = n; _de = d
        self.__dict__['nu'] = _nu; self.__dict__['de'] = _de

    def __setattr__(self, name, value):
        raise TypeError('Error: Rational objects are immutable')

    def __str__(self): return '%d/%d' % (self.nu, self.de)

    def __add__(self, other):
        ans_nu = self.nu * other.de + other.nu * self.de
        ans_de = self.de * other.de
        g = gcd(abs(ans_de), abs(ans_nu))
        ans_nu = ans_nu / g
        ans_de = ans_de / g
        return Rational(ans_nu, ans_de)

    def __sub__(self, other):
        ans_nu = self.nu * other.de - other.nu * self.de
        ans_de = self.de * other.de
        g = gcd(abs(ans_de), abs(ans_nu))
        ans_nu = ans_nu / g
        ans_de = ans_de / g
        return Rational(ans_nu, ans_de)


    def __mul__(self, other):
        ans_nu = self.nu * other.nu
        ans_de = self.de * other.de
        g = gcd(abs(ans_de), abs(ans_nu))
        ans_nu = ans_nu / g
        ans_de = ans_de / g
        return Rational(ans_nu, ans_de)


    def __truediv__(self, other):
        ans_nu = self.nu * other.de
        ans_de = self.de * other.nu
        g = gcd(abs(ans_de), abs(ans_nu))
        ans_nu = ans_nu / g
        ans_de = ans_de / g
        return Rational(ans_nu, ans_de)


    def __eq__(self, other):  
        s = self.nu * other.de
        o = other.nu * self.de
        return s == o
    
    def __ne__(self, other):  
        s = self.nu * other.de
        o = other.nu * self.de
        return s != o

    def __gt__(self, other):  
        s = self.nu * other.de
        o = other.nu * self.de
        return s > o

    def __lt__(self, other):  
        s = self.nu * other.de
        o = other.nu * self.de
        return s < o

    def __ge__(self, other):  
        s = self.nu * other.de
        o = other.nu * self.de
        return s >= o

    def __le__(self, other):  
        s = self.nu * other.de
        o = other.nu * self.de
        return s <= o

def test():
    testsuite = [
        ('Rational(2, 3) + Rational(-70, 40)',
          Rational(-13, 12)),
        ('Rational(-20, 3) - Rational(120, 470)',
          Rational(-976,141)),
        ('Rational(-6, 19) * Rational(-114, 18)',
          Rational(2, 1)),
        ('Rational(-6, 19) / Rational(-114, -28)',
          Rational(-28,361)),

        ('Rational(-6, 19) == Rational(-14, 41)', False),
        ('Rational(-6, 19) != Rational(-14, 41)', True),
        ('Rational(6, -19) > Rational(14, -41)', True),
        ('Rational(-6, 19) < Rational(-14, 41)', False),
        ('Rational(-6, 19) >= Rational(-14, 41)', True),
        ('Rational(6, -19) <= Rational(14, -41)', False),
        ('Rational(-15, 8) == Rational(120, -64)', True),
    ]
    for t in testsuite:
        try:
            result = eval(t[0])
        except:
            print('Error in evaluating ' + t[0]); continue

        if result != t[1]:
            print('Error:  %s != %s' % (t[0], t[1]))

if __name__ == '__main__':
    test()
    
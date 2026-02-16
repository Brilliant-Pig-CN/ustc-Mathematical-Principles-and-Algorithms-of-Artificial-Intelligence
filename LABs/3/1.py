import math 
import numpy as np

class Integrator: 
    def __init__(self, a, b, n): 
        self.a, self.b, self.n = a, b, n
        self.points, self.weights = self.compute_points()
    def compute_points(self): 
        raise NotImplementedError(self.__class__.__name__)
    #raise NotImplementedError(self.__class__.__name__) 的作用是抛出一个 NotImplementedError 异常，
    #并且在异常信息中包含当前类的名称。
    # 这样做的好处是，当开发者调用了一个未实现的方法时，异常信息会明确指出是哪个类的方法未实现，方便调试和定位问题。
    def integrate(self, f):  # 使用积分点（self.point）和权重（self.weights）计算积分，返回积分值 
        # 待完成
        ans = 0.0
        for i in range(len(self.weights)):
            ans += self.weights[i] * f(self.points[i])
        return ans


class Trapezoidal(Integrator):   
    def compute_points(self):    # 示例代码 
        h = float(self.b - self.a) / self.n 
        p = [self.a + i*h for i in range(self.n+1)]
        w = [h/2]+[h]*(self.n - 1) + [h/2]
        #w = [h] + [2*h]*(self.n - 1) + [h] # 但是，这个的w是h, 2h, 求积分时要/2吧（）
        return p, w    # 返回两个列表，分别表示积分点（self.point）和权重（self.weights）

class Simpson(Integrator): 
    def compute_points(self):   
        # 待完成 
        h = float(self.b - self.a) / self.n
        p = [self.a + i * h for i in range ( self.n + 1 )]
        w = [h / 3]
        for i in range(1, self.n):
            w += [2 * h / 3 * (1 + i % 2)]
        w += [h / 3]
        return p, w

class GaussLegendre(Integrator):
    def compute_points(self):   
        h = float(2 * (self.b - self.a)) / (n + 1)
        w = [h / 2]*(self.n + 1)
        p = []
        for i in range(n + 1):
            if i % 2 == 0:
                p += [self.a + h * (i + 1) / 2 - np.sqrt(3) / 6 * h]
            else :
                p += [self.a + h * i / 2 + np.sqrt(3) / 6 * h]
        return p, w 

def test(): 
    def f(x): return (x * math.cos(x) + math.sin(x)) * \
                        math.exp(x * math.sin(x)) 
    # "\"表示一行太长时可以分成多行，实际上是一行，不要在行末加空格 
    def F(x): return math.exp(x * math.sin(x))

def f(x): return (x * math.cos(x) + math.sin(x)) * \
                    math.exp(x * math.sin(x)) 
# "\"表示一行太长时可以分成多行，实际上是一行，不要在行末加空格 
def F(x): return math.exp(x * math.sin(x))

a = 2; b = 3; n = 200 
I_exact = F(b) - F(a) 
tol = 1E-3 
 
methods = [Trapezoidal, Simpson, GaussLegendre] # 三个类 

for method in methods: 
    integrator = method(a, b, n) # 注意此处integrator是一个类的实例，与Integrator类不同，与Integrate类中的integrate函数仅同名，也是不同的东西。 
    I = integrator.integrate(f)  # 调用从Integrate类继承的integrate函数 
    rel_err = abs((I_exact - I) / I_exact) 
    print('%s: %g' % (method.__name__, rel_err)) 
    if rel_err > tol: 
        print('Error in %s' % method.__name__)
        
if __name__ == '__main__': 
    test()
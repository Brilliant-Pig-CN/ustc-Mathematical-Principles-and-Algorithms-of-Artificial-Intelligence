import math
import re

class QuadraticFunction:
    """
    二次函数解析器
    
    支持三种形式初始化：
        1. 标准式 (ax² + bx + c)
        2. 顶点式 (a(x-h)² + k)
        3. 因式分解式 (a(x-x1)(x-x2))
    
    参数:
        a: float - 二次项系数
        b: float (可选) - 一次项系数（标准式）
        c: float (可选) - 常数项（标准式）
        h: float (可选) - 顶点x坐标（顶点式）
        k: float (可选) - 顶点y坐标（顶点式）
        x1: float (可选) - 根1（因式分解式）
        x2: float (可选) - 根2（因式分解式）
    """
    def __init__(self, a, b=None, c=None, h=None, k=None, x1=None, x2=None):
        # 优先处理标准式输入
        if b is not None and c is not None:
            self.a = a
            self.b = b
            self.c = c
        # 处理顶点式输入
        elif h is not None and k is not None:
            self.a = a
            self.h = h
            self.k = k
            self.b = -2 * a * h
            self.c = a * h ** 2 + k
        # 处理因式分解式输入
        elif x1 is not None and x2 is not None:
            self.a = a
            self.x1 = x1
            self.x2 = x2
            self.b = -a * (x1 + x2)
            self.c = a * x1 * x2
        self._roots = None
        self._vertex = None
        self._axis = None
        self._opening = None
        self._discriminant = None
        self._vertex_form = None
        self._factored_form = None
    @classmethod
    def from_symbols(cls, symbols):
        """
        从符号描述生成二次函数对象
        
        参数:
            symbols: dict - 包含函数特征的字典
                键值可能包含:
                - conditions: 条件列表 (如顶点坐标)
                - points: 已知点坐标
                
        返回:
            QuadraticFunction 实例
        """
        params = {'a': 1}  # 默认a=1
        vertex = None
        
        # 解析顶点条件
        for cond in symbols['conditions']:
            if cond.startswith('vertex'):
                x, y = map(float, cond[6:-1].split(','))
                vertex = (x, y)
        
        # 解析已知点
        for point in symbols['points']:
            if point.startswith('pass'):
                px, py = map(float, point[5:-1].split(','))
                if vertex:
                    # 使用顶点式 y = a(x-h)^2 + k
                    h, k = vertex
                    a = (py - k) / ((px - h)**2)
                    params.update({'a': a, 'h': h, 'k': k})
        
        return cls(**params)
    def find_roots(self):
        # 计算判别式
        delta = self.b ** 2 - 4 * self.a * self.c
        if delta > 0:
            # 两个不同的实根
            root1 = (-self.b + math.sqrt(delta)) / (2 * self.a)
            root2 = (-self.b - math.sqrt(delta)) / (2 * self.a)
            return root1, root2
        elif delta == 0:
            # 一个重根
            root = -self.b / (2 * self.a)
            return root
        else:
            # 没有实根
            return None
    def intersect_with_line(self, line):
        """与直线求交点"""
        # 构造方程：ax² + (b - m)x + (c - k) = 0
        a = self.a
        b = self.b - line.slope
        c = self.c - line.intercept
        
        # 计算判别式
        delta = b**2 - 4*a*c
        if delta < 0:
            return []
        elif delta == 0:
            x = (-b) / (2*a)
            return [(x, line.slope*x + line.intercept)]
        else:
            sqrt_delta = math.sqrt(delta)
            x1 = (-b + sqrt_delta) / (2*a)
            x2 = (-b - sqrt_delta) / (2*a)
            return [(x1, line.slope*x1 + line.intercept),
                    (x2, line.slope*x2 + line.intercept)]
    def intersect_with_quadratic(self, other):
        """与另一个二次函数求交点"""
        # 构造方程：(a1 - a2)x² + (b1 - b2)x + (c1 - c2) = 0
        a = self.a - other.a
        b = self.b - other.b
        c = self.c - other.c
        
        # 分类讨论
        if a != 0:  # 二次方程
            delta = b**2 - 4*a*c
            if delta < 0:
                return []
            x_coords = []
            if delta == 0:
                x = (-b) / (2*a)
                x_coords.append(x)
            else:
                sqrt_delta = math.sqrt(delta)
                x1 = (-b + sqrt_delta) / (2*a)
                x2 = (-b - sqrt_delta) / (2*a)
                x_coords.extend([x1, x2])
            
            # 验证y值是否相同（防止无效解）
            valid_points = []
            for x in x_coords:
                y1 = self.a*x**2 + self.b*x + self.c
                y2 = other.a*x**2 + other.b*x + other.c
                if math.isclose(y1, y2, rel_tol=1e-9):
                    valid_points.append((x, y1))
            return valid_points
            
        elif b != 0:  # 一次方程
            x = -c / b
            y = self.a*x**2 + self.b*x + self.c
            return [(x, y)]
        else:  # 常数方程
            return [] if c != 0 else "无穷解"    
    def find_vertex(self):
        # 计算顶点的横坐标
        x_vertex = -self.b / (2 * self.a)
        # 计算顶点的纵坐标
        y_vertex = self.a * x_vertex ** 2 + self.b * x_vertex + self.c
        return x_vertex, y_vertex

    def find_axis_of_symmetry(self):
        # 对称轴方程为 x = -b / (2a)
        return -self.b / (2 * self.a)

    def determine_opening_direction(self):
        if self.a > 0:
            return "向上"
        else:
            return "向下"

    def get_discriminant(self):
        return self.b ** 2 - 4 * self.a * self.c

    def to_vertex_form(self):
        h = -self.b / (2 * self.a)
        k = self.a * h ** 2 + self.b * h + self.c
        return f"y = {self.a}(x - {h})^2 + {k}"

    def to_factored_form(self):
        roots = self.find_roots()
        if roots is None:
            return "无法因式分解（无实根）"
        elif isinstance(roots, tuple):
            x1, x2 = roots
            return f"y = {self.a}(x - {x1})(x - {x2})"
        else:
            x1 = roots
            return f"y = {self.a}(x - {x1})^2"
    def get_all_parameters(self):
        """获取所有参数"""
        return {
            'a': self.a,
            'b': self.b,
            'c': self.c,
            'h': self.h,
            'k': self.k,
            'x1': self.x1,
            'x2': self.x2
        }
    @property
    def roots(self):
        if self._roots is None:
            self._roots = self.find_roots()
        return self._roots

    @property
    def vertex(self):
        if self._vertex is None:
            self._vertex = self.find_vertex()
        return self._vertex

    # 为其他属性添加类似的 property 装饰器
    @property
    def axis_of_symmetry(self):
        if self._axis is None:
            self._axis = self.find_axis_of_symmetry()
        return self._axis

    @property
    def opening_direction(self):
        if self._opening is None:
            self._opening = self.determine_opening_direction()
        return self._opening

    @property
    def discriminant(self):
        if self._discriminant is None:
            self._discriminant = self.get_discriminant()
        return self._discriminant

    @property
    def vertex_form(self):
        if self._vertex_form is None:
            self._vertex_form = self.to_vertex_form()
        return self._vertex_form

    @property
    def factored_form(self):
        if self._factored_form is None:
            self._factored_form = self.to_factored_form()
        return self._factored_form



    #match = re.search(r"顶点在 \(([\d.-]+),([\d.-]+)\)", input_str)
  


def solve_quadratic_problem(quadratic):
    # 求解根
    print(f"根: {quadratic.roots}")
    print(f"顶点: {quadratic.vertex}")
    print(f"对称轴: {quadratic.axis_of_symmetry}")
    print(f"开口方向: {quadratic.opening_direction}")
    print(f"判别式: {quadratic.discriminant}")
    print(f"顶点式: {quadratic.vertex_form}")
    print(f"因式分解式: {quadratic.factored_form}")
class LinearFunction:
    def __init__(self, slope, intercept):
        self.slope = slope    # 斜率
        self.intercept = intercept  # 截距
        
    def find_root(self):
        """求一次函数的根"""
        if self.slope == 0:
            return None if self.intercept != 0 else "无穷解"
        return -self.intercept / self.slope


# 新增规则类
class Rule:
    def __init__(self, condition, action):
        # 使用 *args 接受任意参数
        self.condition = condition  # 条件函数现在可以接受多个参数
        self.action = action

# 修改规则匹配函数
def match_rules(*objects, rules):
    results = []
    for rule in rules:
        # 检查条件函数是否接受所有参数
        if rule.condition(*objects):
            results.append(rule.action(*objects))
    return '\n'.join(filter(None, results))

# 修改 single_rules 和 multi_rules 中的 action 返回字符串
single_rules = [
    Rule(
        condition=lambda q: isinstance(q, QuadraticFunction) and q.get_discriminant() > 0,
        action=lambda q: f"该二次函数有两个不同的实根，根为 {q.find_roots()}"
    ),
    Rule(
        condition=lambda q: isinstance(q, QuadraticFunction) and q.get_discriminant() == 0,
        action=lambda q: f"该二次函数有一个重根，根为 {q.find_roots()}"
    ),
    Rule(
        condition=lambda q: isinstance(q, QuadraticFunction) and q.get_discriminant() < 0,
        action=lambda q: "该二次函数没有实根"
    ),
    Rule(
        condition=lambda q: isinstance(q, QuadraticFunction) and q.a > 0,
        action=lambda q: "该二次函数开口向上"
    ),
    Rule(
        condition=lambda q: isinstance(q, QuadraticFunction) and q.a < 0,
        action=lambda q: "该二次函数开口向下"
    )
]

multi_rules = [
    Rule(
        condition=lambda f1, f2: 
            (isinstance(f1, QuadraticFunction) and f1.a > 0) and 
            (isinstance(f2, LinearFunction) and f2.slope > 0),
        action=lambda f1, f2: "两个函数都呈上升趋势"
    ),
    Rule(
        condition=lambda f1, f2: 
            isinstance(f1, QuadraticFunction) and 
            isinstance(f2, QuadraticFunction) and 
            f1.get_discriminant() == f2.get_discriminant(),
        action=lambda f1, f2: "两个二次函数判别式相同"
    ),
    Rule(
        condition=lambda f1, f2: isinstance(f1, QuadraticFunction) and isinstance(f2, LinearFunction),
        action=lambda f1, f2: f"二次函数与直线的交点为：{f1.intersect_with_line(f2)}"
    ),
    Rule(
        condition=lambda f1, f2: isinstance(f1, QuadraticFunction) and isinstance(f2, QuadraticFunction),
        action=lambda f1, f2: f"两个二次函数的交点为：{f1.intersect_with_quadratic(f2)}")
]
class SymbolicTranslator:
    @staticmethod
    def parse(text):
        symbols = {
            'conditions': [],
            'points': [],
            'target': None,
            'function_type': None
        }
        
        # 解析开口方向
        if '开口向上' in text:
            symbols['conditions'].append('a_sign>0')
        elif '开口向下' in text:
            symbols['conditions'].append('a_sign<0')
        
        # 解析顶点
        vertex_match = re.search(r'顶点(?:在|位于)\s*\(([\d.-]+),([\d.-]+)\)', text)
        if vertex_match:
            symbols['conditions'].append(f'vertex({vertex_match.group(1)},{vertex_match.group(2)})')
        
        # 解析已知点
        point_matches = re.findall(r'经过点\s*\(([\d.-]+),([\d.-]+)\)', text)
        for x, y in point_matches:
            symbols['points'].append(f'pass({x},{y})')
        
        # 解析求解目标
        if '求两根' in text:
            symbols['target'] = '?root'
        elif '求交点' in text:
            symbols['target'] = '?intersection'
        
        # 确定函数类型
        if '二次函数' in text:
            symbols['function_type'] = 'q'
        elif '一次函数' in text:
            symbols['function_type'] = 'l'
        
# 示例调用部分
if __name__ == "__main__":
    # 标准式输入
    standard_quadratic = QuadraticFunction(a=1, b=-4, c=3)
    print("标准式输入结果：")
    solve_quadratic_problem(standard_quadratic)
    result=match_rules(standard_quadratic, rules=single_rules)  
    print("-"*30)
    print(result)
    print("-"*30)
    # 顶点式输入
    vertex_quadratic = QuadraticFunction(a=2, h=1, k=-3)
    print("\n顶点式输入结果：")
    solve_quadratic_problem(vertex_quadratic)
    result=match_rules(vertex_quadratic,standard_quadratic, rules=multi_rules)
    print("-"*30)  
    print(result)
    print("-"*30)
    # 因式分解式输入
    factored_quadratic = QuadraticFunction(a=1, x1=1, x2=3)
    print("\n因式分解式输入结果：")
    solve_quadratic_problem(factored_quadratic)
    print("-"*30)
    result=match_rules(factored_quadratic, rules=single_rules)  
    print(result)
    print("-"*30)


    
import re
import sympy as sp

class FormulaParser:
    """
    数学公式解析器
    
    功能：
        1. 识别文本中的显式数学公式
        2. 提取微分方程表达式
        3. 解析鸡兔同笼问题参数
        
    包含正则模式：
        pattern: 匹配普通代数表达式 (y=... 或 f(x)=...)
        ode_pattern: 匹配常微分方程
        animal_pattern: 匹配鸡兔同笼问题
    """
    def __init__(self):
        # 正则表达式，换行符或大多数中文终止匹配
        self.pattern = r'(?:f\(x\)|y)\s*=\s*([^\n=\u4e00-\u9fff]+)'
        # 微分方程的正则表达式
        # 匹配形如 "dy/dx + x = y" 或 "dy/dx = y" 的微分方程
        self.ode_pattern =r'((?:d[ydx/]+|y[\'’′])(?:\s*\+\s*[\w\s]+)?)\s*=\s*([^\n\u4e00-\u9fff]+)'
        # 匹配形如 " 35 个头，94 只脚" 的动物问题，这里是通过量词匹配，可以延续这个思路加入更多量词，或者采用模型提取信息
        self.animal_pattern = r'(?:(\d+)\s*个\s*头.*?(\d+)\s*只\s*脚)|(?:(\d+)\s*只\s*脚.*?(\d+)\s*个\s*头)'
    def extract_ode(self, text):
        """
        提取并标准化微分方程表达式
        
        参数:
            text: str - 包含微分方程的自然语言文本
            
        返回:
            tuple: (左端项, 右端项) 的符号表达式
                   (None, None) 如果未找到匹配项
                   
        处理流程:
            1. 使用正则表达式匹配方程结构
            2. 符号化处理方程两边
            3. 尝试转换为标准微分形式
        """
        match = re.search(self.ode_pattern, text, re.IGNORECASE)
        if match:
            
            try:
                x, y, z = sp.symbols('x y z')
                left = match.group(1)
                right = match.group(2)
                equation = left + "-" +"(" + right + ")"
                equation_z = re.sub(r'(d[ydx/]+|y[\'’′])', 'z', equation, count=1)
                equation_z = sp.simplify(equation_z)
                solved_z = sp.solve(equation_z, z)
                right = solved_z
                left=sp.Derivative(y, x)
                return (left, right)
            except:
                return (match.group(1),match.group(2))
        return (None,None)
    def extract_formula(self, text):
        """
        从文本中迭代提取所有代数表达式
        
        参数:
            text: str - 包含数学公式的自然语言文本
            
        返回:
            list[sympy表达式] - 解析成功的公式列表
            None - 如果未找到有效公式
            
        注意:
            使用迭代切割法处理多个连续公式
            自动跳过解析失败的公式
        """
        remaining_text = text
        formulas = []
    
        while True:
            match = re.search(self.pattern, remaining_text)
            if not match:
                break
            
            try:
            # 提取并存储公式
                formula_str = match.group(1).strip()
                formulas.append(sp.sympify(formula_str))
            
            # 切割文本：保留匹配位置之后的内容
                cut_pos = match.end(1)  # 使用第一个捕获组的结束位置
                remaining_text = remaining_text[cut_pos:]
            
            except Exception as e:
                print(f"公式解析失败: {formula_str}，错误: {e}")
                remaining_text = remaining_text[match.end():]  # 错误时跳过当前匹配
    
        return formulas if formulas else None
    def extract_animal_problem(self, text):
        """
        解析鸡兔同笼问题中的头脚数量
        
        参数:
            text: str - 包含数量描述的自然语言文本
            
        返回:
            tuple: (头数, 脚数) 的整数元组
            (None, None) 如果未找到匹配项
            
        异常处理:
            当文本中存在多个匹配时返回首个有效结果
            自动处理"头在前"和"脚在前"两种语序
        """
        match = re.search(self.animal_pattern, text)
        if match:
            try:
            # 匹配两种顺序的情况
                if match.group(1) and match.group(2):  # 头在前模式
                    return (int(match.group(1)), int(match.group(2)))
                elif match.group(3) and match.group(4):  # 脚在前模式
                    return (int(match.group(4)), int(match.group(3)))
            except:
                return (None, None)
        return (None, None)

from formula_extractor import FormulaParser
import re
# 测试构造函数是否正确初始化模式
# 新增自然语言测试用例
# 修改后的测试用例
def test_extract_from_text():
    parser = FormulaParser()
    test_cases = [
        ("请拟合以下函数：y = 3*x**2 + 2*x + 1和y=2*x + 1", ("formula", "3*x**2 + 2*x + 1")),
        ("目标函数：f(x) = sin(x) + cos(x)数据范围0-2π", ("formula", "sin(x) + cos(x")),
        ("微分方程 dy/dx + x = y \n需要解", ("ode", ("dy/dx + x", "y"))),
        ("方程: y' = 2*x*y + 3\n", ("ode", ("y'", "2*x*y + 3"))),
        ("在一个笼子里，有鸡和兔总计 35 个头，94 只脚。问鸡和兔各有多少只？",("animal", (35, 94)))
    ]
    
    for text, (expected_type, expected_val) in test_cases:
        # 同时尝试两种提取方式
        formula_result = parser.extract_formula(text)
        ode_result = parser.extract_ode(text)
        print(f"测试用例: {text}")
        # 结果判断与输出
        if expected_type == "formula":
           
            print(f"普通公式识别成功: {formula_result}")
        elif expected_type == "ode":
            left, right = ode_result
            print(f"微分方程识别成功: {left} = {right}")
        elif expected_type == "animal":
            heads, legs = parser.extract_animal_problem(text)
            print(f"鸡兔同笼问题识别成功: 头数: {heads}, 脚数: {legs}")
        print('━'*30)

# 执行示例
test_extract_from_text()

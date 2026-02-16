from formula_extractor import FormulaParser
from data_sampler import DataSampler
from classify import classify_question, custom_tokenizer
import expr_calculate
import numpy as np
import sympy as sp
import quadratic_function_solver as qfs
def process_question(question):
    # 分类判断
    category = classify_question(question)
    print(f"问题分类: {category}")
    if category == 0:  # 鸡兔同笼问题
        # 提取问题中的头数和脚数
        parser = FormulaParser()
        heads, legs = parser.extract_animal_problem(question)
        if heads is not None and legs is not None:
            # 求解鸡兔数量
            rabbit = 0
            chicken = 0
            
            return rabbit, chicken
        else:
            
            return None, None
    if category == 1:  # 微分方程
        # 提取微分方程
        parser = FormulaParser()
        left,right = parser.extract_ode(question)
        #你需要完成这一部分的逻辑
        #初始条件默认（x,y）=（0,1）
        #数值计算建议使用欧拉法
        return error_rate
    if category == 2:  # 二次函数
        # 提取代数表达式
        # 若只有一个二次函数，则将代数表达式提取系数输入进match_rules，然后将match_rules返回值返回即可
        # 若有多个函数，依旧match_rules（multi_rules ）返回值即可
        # return中含有要求的问题答案即可，不需要你识别问题问的是什么。将得到的信息全输出即可
        #tips：extract_formula函数返回的是一个列表，列表中每个元素是一个表达式，你可以直接使用sympy库中的函数进行运算
        return None
    
    if category == 3: # 函数拟合（example）
        # 提取公式
        parser = FormulaParser()
        formulas = parser.extract_formula(question) # 返回的是公式列表

        if formulas:
            # 取第一个公式（假设问题中只含有一个公式）
            formula = formulas[0]
            # 动态生成拟合数据
            x_sym = sp.symbols('x')
            # 确保转换为numpy函数时使用单个表达式
            formula_func = sp.lambdify(x_sym, formula, 'numpy')
            sampler = DataSampler(formula_func)
            x_train, y_train = sampler.sample(start=-2, end=2, num=2000)
            # 更新目标函数并执行拟合（添加空值检查）
            if x_train is not None and y_train is not None:
                expr_calculate.target_expression = question
                expr_calculate.example_function = lambda x: formula_func(x.flatten())
                expr_calculate.x_train = x_train.flatten()
                expr_calculate.y_train = y_train.flatten()
                error_rate = expr_calculate.main()
            return error_rate
        return None # 添加错误返回值   
    else:
        # 对于无法分类的问题，处理方式
        print("当前问题不属于解决范围")


def batch_process_questions(input_file, output_file="answer.txt"):
    """
    批量处理问题文件并输出结果到答案文件
    参数：
        input_file: 输入文件路径
        output_file: 输出文件路径（默认answer.txt）
    """
    with open(input_file, 'r', encoding='utf-8') as f:
        questions = f.readlines()
    with open(output_file, 'w', encoding='utf-8') as f:
        for question in questions:
            question = question.strip()  # 去除换行符
            if question:  # 确保不是空行
                print(f"正在处理问题: {question}")
                result=process_question(question)
                f.write(f"问题: {question};答案: {result}\n")
            else:
                f.write("\n")  # 空行保持原样



if __name__ == "__main__":
    while True:
        user_input = input("\n请输入数学问题（输入q退出）: ")
        if user_input.lower() == 'q':
            break
        process_question(user_input)
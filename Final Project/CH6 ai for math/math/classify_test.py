import classify as cl
question1 = "拟合代数表达式 y = 3*x + 5"
question2 = "32只头，共94只脚。求鸡兔各多少只？"

category1 = cl.classify_question(question1)
category2 = cl.classify_question(question2)

print(f"问题 1 分类结果: {category1}")
print(f"问题 2 分类结果: {category2}")
 
import numpy as np
import pandas as pd

# 环境参数
grid_size = (3, 3)  # 网格尺寸
states = [(i, j) for i in range(grid_size[0]) for j in range(grid_size[1])] # 所有状态
terminal = (2, 1)   # 终止状态
actions = {
    '↑': (-1, 0),
    '↓': (1, 0),
    '←': (0, -1),
    '→': (0, 1),
}   # 动作 A
gamma = 1.0     # 折扣因子

# 初始策略：均匀随机
policy = {s: {a: 1/4 for a in actions} for s in states if s != terminal}

# 转移与奖励
def step(s, a):
    if s == terminal:   # 如果已经到达终止状态，保持不变
        return s, 0
    di, dj = actions[a]     # 获取动作对应的位移
    ni, nj = s[0] + di, s[1] + dj   # 计算下一个状态
    if 0 <= ni < grid_size[0] and 0 <= nj < grid_size[1]:
        next_s = (ni, nj)   # 如果在网格内，移动到新状态
    else:
        next_s = s  # 如果越界，保持在原状态
    reward = 0 if next_s == terminal else -1    # 奖励：到达终止状态时为0，否则为-1
    return next_s, reward   

# 迭代式策略评估
def policy_evaluation(policy, theta=1e-4):
    V = {s: 0.0 for s in states}    # 初始化价值函数
    while True:
        delta = 0   # 初始化收敛差
        for s in states:    # 遍历所有状态
            if s == terminal:   # 如果是终止状态，跳过
                continue
            # TODO:
            v_new = 0.0  # 新的状态价值
            v = V[s]
            # 对每个动作按策略加权
            for a, pa in policy[s].items():
                # TODO:
                next_s, reward = step(s, a)
                v_new += pa * (reward + gamma * V[next_s])
            V[s] = v_new
            # TODO:
            delta = max(delta, abs(V[s] - v))
        if delta < theta:
            break
    return V

# 策略改进
def policy_improvement(V):
    new_policy = {}
    for s in states:
        if s == terminal:
            continue
        # 计算所有动作的Q值
        q_vals = {}
        for a in actions:
            # TODO:
            next_s, reward = step(s, a)
            q_vals[a] = reward + gamma * V[next_s]
        # 找到最大Q值对应的动作集
        max_q = max(q_vals.values())
        best_as = [a for a, q in q_vals.items() if np.isclose(q, max_q)]
        prob = 1 / len(best_as)
        new_policy[s] = {a: (prob if a in best_as else 0.0) for a in actions}
    return new_policy

# 策略迭代
def policy_iteration():
    current_policy = policy.copy()
    while True:
        # 1. 按当前策略评估价值函数
        V = policy_evaluation(current_policy)
        # 2. 改进策略
        new_policy = policy_improvement(V)
        # 3. 检查策略是否稳定
        if all(new_policy[s] == current_policy[s] for s in new_policy):
            return V, new_policy
        current_policy = new_policy

# 运行
V_opt, policy_opt = policy_iteration()

# 输出结果
v_matrix = np.array([[V_opt[(i, j)] for j in range(3)] for i in range(3)])
p_matrix = np.array([[ ''.join([a for a in actions if policy_opt.get((i,j), {}).get(a,0)>0])
                       for j in range(3)] for i in range(3)])

df_values = pd.DataFrame(v_matrix, index=[f"Row {i}" for i in range(3)],
                         columns=[f"Col {j}" for j in range(3)])
df_policy = pd.DataFrame(p_matrix, index=[f"Row {i}" for i in range(3)],
                         columns=[f"Col {j}" for j in range(3)])

print("Optimal Value Function V*：")
print(df_values)
print("\nOptimal Policy π*：")
print(df_policy)

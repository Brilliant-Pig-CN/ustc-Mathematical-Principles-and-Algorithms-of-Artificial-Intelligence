import numpy as np

class DataSampler:
    def __init__(self, formula):
        self.formula = formula
        
    def sample(self, start=-5, end=5, num=200):
        x = np.linspace(start, end, num).reshape(-1, 1)
        y = self.formula(x)
        return x, y

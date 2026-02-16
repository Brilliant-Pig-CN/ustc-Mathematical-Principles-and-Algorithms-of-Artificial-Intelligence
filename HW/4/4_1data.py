import numpy as np
x = np.array([[0.2],[0.3]])
w1 = np.array([[0.6,0.2],[0.1,0.7]])
w2 = np.array([[0.5,0.8]])
y0 = np.array([[0.5]])
def f(x):
    return np.where(x>0, x, 0)

def pf(x):
    return np.where(x>0, 1, 0)

l = 1
#learning rate

for i in range(3):
    # Forward pass
    z1 = np.dot(w1,x)
    a1 = f(z1)
    z2 = np.dot(w2,a1)
    y = f(z2)
    L = 0.5*(y-y0)**2
    print("order:",i)
    print(" z1:","\n",z1)
    print(" z2:",z2)
    print(" y:",y[0,0]," L:",L[0,0])
    # Backward pass
    e2 = (y-y0)*pf(z2)
    e1 = np.dot(w2.T,e2)*pf(z1)
    # Update weights
    w2 -= l * np.dot(e2,a1.T)
    w1 -= l * np.dot(e1,x.T)
    # Update inputs
    print(" e2:",e2)
    print(" e1:",e1)
    print(" w2:",w2)
    print(" w1:",w1)


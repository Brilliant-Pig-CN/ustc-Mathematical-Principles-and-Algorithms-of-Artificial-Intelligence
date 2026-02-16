class Parent:
    def __init__(self):
        self.c = 1
    def m(self):
        print('Calling m in class Parent')
	
class Child1(Parent):
    def __init__(self):  
        super().__init__()  
        self.d = 2
    def m(self):  
        print('Calling m in class Child1')
	
class Child2(Parent):
    def m(self):  
        super().m()  
        print('Calling m in class Child2')

class Child3(Parent):
    def __init__(self):  
        self.f = 3
    def m2(self):
        print('Calling m2 in class Child3')	
	
c1 = Child1()           
c2 = Child2()           
c3 = Child3()           
p = Parent()            
c1.m()                  
c2.m()                  
c3.m()                  
p.m()                   
print(c1.__dict__)      
print(c2.__dict__)      
print(c3.__dict__) 
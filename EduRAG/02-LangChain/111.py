class Test(object):
    def __init__(self, name):
        self.name = name
    def __or__(self, other):
        return MySequence(self, other) # MySequence对象
    def __str__(self):
        return self.name

class MySequence(object):
    def __init__(self, *args):
        self.sequence = []
        for arg in args:
            self.sequence.append(arg)
    def __or__(self, other):
        self.sequence.append(other)
        return self # MySequence对象
    def run(self):
        for i in self.sequence:
            print(i)

if __name__ == '__main__':
    a = Test('a')
    b = Test('b')
    ab = a | b # a.__or__(b)
    ab.run()
    print(type(ab)) # <class '__main__.MySequence'>

    c = Test('c')
    abc = a | b | c  # ab | c # ab.__or__(c)
    abc.run()
    print(type(abc)) # <class '__main__.MySequence'>

    # 查看下边导入的类的继承关系
    from langchain_core.runnables.base import Runnable
    from langchain_core.prompts import PromptTemplate
    from langchain_community.llms.tongyi import Tongyi
    from langchain_ollama import ChatOllama
    from langchain_openai import ChatOpenAI
# a.py
if __name__ == '__main__':
    # 直接执行时，使用绝对导入
    from b import *
else:
    # 作为包导入时，使用相对导入
    from .b import *


def fun():
    print('hello fun')
if __name__ == '__main__':
    # 直接使用函数名
    print(hello("Python"))  # Hello, Python!
    print(add(10, 20))      # 30

    # 注意：这样不能直接使用 b.Calculator
    # 需要额外导入
    from b import Calculator
    calc = Calculator()
# list1 = [2, 3, 4]
# list2 = [1, 2, 3]
# a = list1 + list2
# print(a)
# drug_detail=[
#     "桂林南药布美他尼片(布美他尼片)",
#     "金诃藏药仁青芒觉"]

# for value in drug_detail:
#     word_list = value.split('(')
#     print(word_list)
#     if len(word_list) == 2:
#         a = word_list[-1].rstrip(')')
#         print(a)

# a = "{name1}很漂亮,{name2}也很漂亮".format(name1="张三", name2="李四")
# print(a)
# a = "{}很漂亮".format("张三")
# print(a)
# #
# a = "{0}很漂亮".format("张三")
# print(a)
# a = "{0}很漂亮,{1}也很漂亮".format("张三", "李四")
# print(a)
# #
# a = "{name}:很漂亮,她的年龄是:{{'{age}'}}".format(name="张三", age=18)
# print(a)
# b = """MERGE(n:{label}{{name:'{entity_name}'}})""".format(
#             label="药品", entity_name="阿莫西林")
# print(b)
# #
# # list1 = [1, 2, 0, 4]
# # for i in list1:
# #     # try:
# #     print(1/i)
# #     # except Exception as e:
# #     #     print(e)
# #     # finally:
# #     #     print('nihao')
#
b = """MATCH(p:{head_type}),(q:{tail_type})
                   WHERE p.name='{head}' AND q.name='{tail}'
                   MERGE (p)-[r:{relation}]->(q)""".format(
    head_type="疾病", tail_type="食物", head="肺不张".replace("'", ""),
    tail="螃蟹".replace("'", ""), relation="not_eat")
print(b)
#
# print("'{name}'你很美".format(name="zhangsan"))
#
#


list1 = [[1, 2, 3], [1, 2, 3], [10, 21, 3]]
# a = set(list1)
alist = [1, 2, 3, 3,4]
b = set(alist)
print(b)
# value1, value2, value3  = [1, 2, 3]
# for value1, value2, value3 in list1:
#     print(value1)
#     print(value2)
#     print(value3)
#     print("*"*80)

# dict1 = {"name": "lucy", "age":20}
# # print(dict1["name1"])
# print(dict1.get("name", 2))
# import torch
# a = torch.tensor([[True,False],[True, True]])
# print(a.sum(1))
from sklearn.metrics import classification_report
import numpy as np

# 假设真实标签和预测标签如下
y_true = np.array([0, 1, 2, 2, 2])
y_pred = np.array([0, 0, 2, 2, 1])

# 指定目标名称，仅关注大于0的类别
target_names = ['class O', 'class 1', 'class 2']

# 打印分类报告
print(classification_report(y_true, y_pred, target_names=target_names))

# a = "nihao"
# if a.startswith("i"):
#     print("正确")
# a = []
# if a:
#     print("是非空列表")
#
# if len(a) != 0:
#     print("是非空列表")

# dict1 = {1: 2}
# print(dict1.get(2, 3))

# import torch.nn as nn
# import torch
# embed = nn.Embedding(2, 3, padding_idx=2)
# input = torch.tensor([[1, 1, 1,],
#                       [0, 0, 1]])
# print(embed(input))
import torch
a = torch.tensor([[1.0, 2.0, 3.0, 0.0, 0.0],
                  [3.0, 4.0, 4.0, 5.0, 0.0]])
print(a.shape)

b = (a != 0).long()
print(f'b-->{b}')
c = torch.randn(2, 5, 6)

print(c)
print(c.shape)
b1 = b.unsqueeze(-1)
print(b1.shape)
print(c*b1)
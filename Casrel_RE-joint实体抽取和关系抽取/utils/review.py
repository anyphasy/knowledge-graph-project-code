# from collections import defaultdict
#
#
# a = defaultdict(tuple)
# a[2] = (2,)
# print(a)

# from random import choice
# list1 = [1, 2, 3, 4]
# print(choice(list1))

# def fun(**kwargs):
#     print(kwargs)
#
# # fun(a=2, b=3)
# fun(**{'a': 2, 'b': 3})

# import torch
# # a = torch.randn(3, 4, 1)
# # print(a)
# # b = a.repeat(1, 2, 3)
# # print(b)
# c = torch.tensor([[1.0, 0.0, 0.0,],
#                   [1.0, 1.0, 0.0]])
# print(torch.sum(c))

import torch
# a = torch.tensor([[[[0.1],
#                     [0.5],
#                     [0.5]],
#                    [[2.8],
#                     [4.5],
#                     [5.6]]]])
# #[1, 2, 3, 1]
# print(a.shape)
# print(a.squeeze())
# print(a.squeeze().shape)
# a = torch.tensor([1.0])
# print(a.unsqueeze(1).shape)
# print(a.unsqueeze(0).shape)

# b = torch.tensor([1.0, 0.0, 2.0, 1.0, 0.0])
# print(torch.arange(0, len(b)))
# print(torch.arange(0, len(b))[b == 1])
# print(a >= 0.5)
# a[a>=0.5] = 1
# print(a)
# a[a<0.5] = 0
# print(a)

# a = torch.randn(2, 3, 4)
# print(a)
#
# # print(a[1, 2:].shape) #[1, 4]--[[-0.1679,  1.1050, -1.2216,  1.1016]]
# # print(a[1, 2].shape) #[4]->[-0.1679,  1.1050, -1.2216,  1.1016]
# # print(a[:, 1].shape) # [2, 4]
# # print(a[:, 1, :].shape) # [2, 4]
# # print(a[:, :1, 3].shape) # [2, 1]
# # print(a[:, 2, :3].shape) # [2, 3]
# # print(a[:, :2, :3].shape) # [2, 2, 3]
# print(a[:, :, :].shape) # [2, 3, 4]

# alist = [(1, 44)]
# alist = alist*4
# print(alist)


# 中心扩展法
def countSubstrings01(s: str) -> int:
    # 辅助函数：计算以 left 和 right 为中心的回文子串数量
    def count_palindromes_around_center(left: int, right: int) -> int:
        count = 0
        # 从中心向两边扩展，直到不再是回文或超出字符串边界
        while left >= 0 and right < len(s) and s[left] == s[right]:
            count += 1  # 找到一个回文子串，计数加1
            left -= 1  # 向左扩展
            right += 1  # 向右扩展
        return count

    total_count = 0  # 初始化回文子串的总计数器

    # 遍历字符串中的每个字符
    for i in range(len(s)):
        # 以单个字符为中心` 例如'aba'
        total_count += count_palindromes_around_center(i, i)

        # 以两个字符为中心 例如 'abba'
        total_count += count_palindromes_around_center(i, i + 1)

    return total_count  # 返回总的回文子串数量

s = "abc"
print('"abc"中心扩展法 -->', countSubstrings01(s))  # 输出: 3，回文子串为 "a", "b", "c"
s = "aaa"
print('"aaa"中心扩展法 -->', countSubstrings01(s))  # 输出: 6，回文子串为 "a", "a", "a", "aa", "aa", "aaa"


# 动态规划法
def countSubstrings02(s: str) -> int:
    n = len(s)  # 获取字符串的长度
    dp = [[False] * n for _ in range(n)]  # 初始化一个 n x n 的二维布尔数组，用于记录子串是否为回文，
    count = 0  # 初始化回文子串计数器

    # 遍历所有可能的子串长度，从 1 到 n
    for length in range(1, n + 1):  # length 是当前子串的长度
        for i in range(n - length + 1):  # 字符串中lenth长度的字串数量
            j = i + length - 1  # 计算子串的结束位置
            if s[i] == s[j]:  # 首尾字符相等是回文的必要条件
                if length == 1 or length == 2 :
                    # 如果子串长度为 1 或 2，且首尾字符相等，则一定是回文
                    dp[i][j] = True
                else:
                    # 如果子串长度大于 2，还需判断去掉首尾后的子串是否为回文
                    dp[i][j] = dp[i + 1][j - 1]

            # 如果当前子串是True，增加计数器

            if dp[i][j]:
                count += 1

    return count  # 返回总的回文子串数量


# 示例用法
print('*' * 66)
s = "abc"
print('"abc"动态规划法 -->', countSubstrings02(s))  # 输出: 3，回文子串为 "a", "b", "c"
s = "aaa"
print('"aaa"动态规划法 -->', countSubstrings02(s))  # 输出: 6，回文子串为 "a", "a", "a", "aa", "aa", "aaa"


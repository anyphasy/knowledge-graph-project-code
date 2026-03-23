# # list1 = [1, 4, 5]
# # list2 = [1, 2, 3]
# # list3 = [1, 2, 3]
# # list1.extend(list2)
# # list1.extend(list3)
# # print(list1)
# # import numpy as np
# # a = np.array([[1, 2, 3], [4, 5, 6]])
# # print(a.ndim) # [2, 3]; 6
#
# # print('epoch:%04d,------------loss:%.2f' % (1, 1.2))
# #
# from sklearn.metrics import precision_score
#
# # 假设的真实标签和预测结果
# golds = [0, 1, 1, 2]  # 例如，0代表类别A，1代表类别B，2代表类别C
# preds = [0, 1, 2, 2]
# # 0-->pred(预测对)=1,gold=1, acc=1
# # 1-->pred(预测对)=1, gold=2, acc=0.5
# # 2-->pred(预测对)=1, gold =1, acc=1
#
# # macro = 1+0.5+1 / 3 = 0.833
# # 使用macro平均计算精度
# # macro_precision = precision_score(golds, preds, average='macro')
# # macro_precision = precision_score(golds, preds, average='micro')
# macro_precision = precision_score(golds, preds, average='weighted')
# print(f"Macro Precision: {macro_precision}")
#
# # precision_score(y_true, y_pred, average="weighted") = 0.875
# # 计算过程：
# # 1、考虑y_pred里面对每个样本的预测的准确率，看到预测三个类别【0，1， 2】
# # 预测类别0的准确率（预测0的总个数其中预测对的占比）：1/1 = 1
# # 预测类别1的准确率（预测1的总个数其中预测对的占比）：1/1 = 1
# # 预测类别2的准确率（预测2的总个数其中预测对的占比）：1/2 = 0.5
# # 2、计算average="weighted"的精确率，考虑真实样本的占比
# # 类别0的precision_:1/4 *1 = 0.25*1 = 0.25
# # 类别1的precision_:2/4 * 1 = 0.5*1 = 0.5
# # 类别2的precision_:1/4 * 0.5 = 0.25*0.5=0.125
# # 3、整体指标：0.5+0.125+0.25 = 0.875
# # '''

# list1 = [1, 2]
# list2 = [2, 3, 4]
# a = zip(list1, list2)
# print(list(a))
# list1 = []
# if not list1:
#     print('hello')
# 一、螺旋顺序遍历矩阵的解法
# 通过模拟螺旋遍历的过程，按照“右→下→左→上”的顺序遍历矩阵。
def spiral_order(matrix):
    if not matrix:
        return []

    result = []
    top, bottom = 0, len(matrix) - 1
    left, right = 0, len(matrix[0]) - 1

    while top <= bottom and left <= right:
        # 从左到右遍历顶部行
        for i in range(left, right + 1):
            result.append(matrix[top][i])
        top += 1

        # 从上到下遍历右侧列
        for i in range(top, bottom + 1):
            result.append(matrix[i][right])
        right -= 1

        if top <= bottom:
            # 从右到左遍历底部行
            for i in range(right, left - 1, -1):
                result.append(matrix[bottom][i])
            bottom -= 1

        if left <= right:
            # 从下到上遍历左侧列
            for i in range(bottom, top - 1, -1):
                result.append(matrix[i][left])
            left += 1

    return result

def spiral_matrix_test():
    # 示例
    matrix = [
        [1, 2, 3],
        [4, 5, 6],
        [7, 8, 9]
    ]
    print("螺旋顺序遍历结果:", spiral_order(matrix))


# 二、螺旋顺序生成矩阵的解法
# 通过模拟螺旋填充的过程，按照“右→下→左→上”的顺序填充矩阵
def generate_spiral_matrix(n):
    matrix = [[0] * n for _ in range(n)]
    num = 1
    top, bottom = 0, n - 1
    left, right = 0, n - 1

    while top <= bottom and left <= right:
        # 从左到右填充顶部行
        for i in range(left, right + 1):
            matrix[top][i] = num
            num += 1
        top += 1

        # 从上到下填充右侧列
        for i in range(top, bottom + 1):
            matrix[i][right] = num
            num += 1
        right -= 1

        if top <= bottom:
            # 从右到左填充底部行
            for i in range(right, left - 1, -1):
                matrix[bottom][i] = num
                num += 1
            bottom -= 1

        if left <= right:
            # 从下到上填充左侧列
            for i in range(bottom, top - 1, -1):
                matrix[i][left] = num
                num += 1
            left += 1

    return matrix

def generate_spiral_matrix_test():
    # 示例
    n = 3
    print("螺旋矩阵:")
    for row in generate_spiral_matrix(n):
        print(row)

if __name__ == '__main__':
    # spiral_matrix_test()
    generate_spiral_matrix_test()
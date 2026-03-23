# %reset -f
from tqdm import tqdm
import pandas as pd
from config import *
from utils.data_loader import *
from utils.process import *
from model.CasrelModel import *
# coding:utf-8
# 清除变量
# 定义主训练方法：统筹整个训练流程，控制训练轮数，保存最优模型
import os

current_dir = os.path.dirname(os.path.abspath(__file__))
def mode2train(model, train_iter, dev_iter, optimizer, conf):
    '''
    :param model: 初始化的CasRel模型实例
    :param train_iter: 训练集DataLoader → 迭代返回(inputs, labels)批次数据
    :param dev_iter: 验证集DataLoader → 迭代返回(inputs, labels)批次数据
    :param optimizer: 优化器（如Adam）→ 用于更新模型参数
    :param conf: 配置类实例 → 包含epochs、学习率等超参数
    :return: 无返回值，训练完成后保存最终模型和最优模型
    '''
    # 从配置中获取训练总轮数（如epochs=10）
    epochs = conf.epochs
    # 初始化最优三元组F1值（用于保存最优模型），初始值设为0
    best_triple_f1 = 0
    # 遍历每个训练轮次（epoch）
    for epoch in range(epochs):
        # 执行单轮训练，并更新最优三元组F1值
        # train_epoch返回当前轮次训练后验证集的最优triple_f1
        best_triple_f1 = train_epoch(
            model, train_iter, dev_iter, optimizer, best_triple_f1, epoch)
        # break
    # 训练结束后，保存最终的模型参数（最后一轮的参数）
    # state_dict()：保存模型的可学习参数（权重、偏置等）
    torch.save(model.state_dict(), os.path.join(current_dir, 'save_model/my_last_model.pth'))
    
# 定义单轮训练函数：执行单epoch的训练，包含训练+验证+模型保存逻辑


def train_epoch(model, train_iter, dev_iter, optimizer, best_triple_f1, epoch):
    '''
    :param model: CasRel模型实例
    :param train_iter: 训练集DataLoader
    :param dev_iter: 验证集DataLoader
    :param optimizer: 优化器
    :param best_triple_f1: 当前最优的三元组F1值
    :param epoch: 当前训练轮次（从0开始）
    :return: 更新后的最优三元组F1值
    '''
    # 遍历训练集每个批次（enumerate获取批次索引step，tqdm显示训练进度条）
    # inputs: 模型输入字典 → {'input_ids':[batch_size, seq_len], 'mask':[batch_size, seq_len], ...}
    # labels: 标签字典 → {'sub_heads':[batch_size, seq_len], 'obj_heads':[batch_size, seq_len, num_rel], ...}
    for step, (inputs, labels) in enumerate(tqdm(train_iter, desc='Casrel模型训练')):
        # 模型切换到训练模式（开启Dropout/BatchNorm，更新参数）
        model.train()
        # 1. 模型前向传播：输入批次数据，获取预测结果
        # logits: 预测结果字典 → {'pred_sub_heads':[4,70,1], 'pred_sub_tails':[4,70,1], ..., 'mask':[4,70]}
        logits = model(**inputs)
        # 2. 计算损失值：融合预测结果和真实标签，调用模型的compute_loss方法
        # **logits：解包预测结果字典；**labels：解包真实标签字典
        # loss: 标量张量 → 当前批次的总损失值（主实体+宾语+关系损失之和）
        loss = model.compute_loss(**logits, **labels)
        # 3. 梯度清零：避免上一批次的梯度累积，必须在反向传播前执行
        optimizer.zero_grad()
        # 注：model.zero_grad() 效果等价，二选一即可
        # 4. 反向传播：计算损失对所有可学习参数的梯度
        loss.backward()
        # 5. 参数更新：根据梯度更新模型参数（优化器核心步骤）
        optimizer.step()
        # 打印当前批次索引（可选，用于调试查看训练进度）
        # print(step)
        # 每训练500个批次，执行一次验证（评估模型效果，避免频繁验证耗时）
        if (step+1) % 500 == 0:
        # if (step) % 500 == 0:
            # 调用model2dev函数验证模型，返回评估指标
            # results: 元组 → (sub_precision, sub_recall, sub_f1, triple_precision, triple_recall, triple_f1, df)
            results = model2dev(model, dev_iter)
            # 打印验证集指标详情（DataFrame），直观查看主实体/三元组的TP/P/R/F1
            print(f'DataFrame-->')
            print(results[-1])
            # 如果当前验证集的三元组F1值超过历史最优值，更新最优值并保存模型
            # results[-2] → triple_f1（元组倒数第二个元素）
            if results[-2] > best_triple_f1:
                best_triple_f1 = results[-2]
                # 保存最优模型参数（按三元组F1值筛选）
                # torch.save(model.state_dict(), './save_model/ai22_best_f1.pth')
                # 格式化打印训练日志：包含轮次、批次、各项指标、训练损失
                print('epoch:{},'
                      'step:{},'
                      'sub_precision:{:.4f}, '          # 主实体精确率（保留4位小数）
                      'sub_recall:{:.4f}, '             # 主实体召回率
                      'sub_f1:{:.4f}, '                 # 主实体F1值
                      'triple_precision:{:.4f}, '       # 三元组精确率
                      'triple_recall:{:.4f}, '          # 三元组召回率
                      'triple_f1:{:.4f},'               # 三元组F1值（核心指标）
                      'train loss:{:.4f}'.format(epoch,  # 当前训练轮次
                                                 step,  # 当前训练批次
                                                 results[0],  # sub_precision
                                                 results[1],  # sub_recall
                                                 results[2],  # sub_f1
                                                 # triple_precision
                                                 results[3],
                                                 results[4],  # triple_recall
                                                 results[5],  # triple_f1
                                                 loss.item()))  # 当前批次损失值（张量转标量）
        # print('已跳过')
        # break

    # 返回更新后的最优三元组F1值，供主训练函数更新
    return best_triple_f1


def model2dev(model, dev_iter):
    '''
    验证模型效果：计算主实体、三元组（宾语+关系）的精确率(P)、召回率(R)、F1值
    :param model: 训练好的CasRel模型
    :param dev_iter: 验证集DataLoader → 每个批次返回(inputs, labels)
    :return: sub_precision/sub_recall/sub_f1（主实体指标）、triple_precision/triple_recall/triple_f1（三元组指标）、df（详细指标表）
    '''
    model.eval()  # 模型切换到评估模式（关闭Dropout/BatchNorm，固定参数）
    # 定义DataFrame存储评估指标：
    # columns=TP(正确预测数)、PRED(总预测数)、REAL(总真实数)、p(精确率)、r(召回率)、f1(F1值)
    # index=sub(主实体)、triple(三元组)
    df = pd.DataFrame(columns=['TP', 'PRED', "REAL",
                      'p', 'r', 'f1'], index=['sub', 'triple'])
    # 将df中所有NaN值填充为0（初始化指标）
    df.fillna(0, inplace=True)
    # 遍历验证集每个批次（tqdm显示进度条，直观查看验证进度）
    # inputs: 模型输入字典 → {'input_ids':[batch_size, seq_len], 'mask':[batch_size, seq_len], ...}
    # labels: 标签字典 → {'sub_heads':[batch_size, seq_len], 'obj_heads':[batch_size, seq_len, num_rel], ...}
    for inputs, labels in tqdm(dev_iter):
        # 模型前向传播，获取预测结果
        # logist: 预测结果字典 → 包含所有模型输出
        # logist['pred_sub_heads']: [batch_size, seq_len, 1]（示例：[4,70,1]）→ 主实体开始位置概率
        # logist['pred_sub_tails']: [batch_size, seq_len, 1]（示例：[4,70,1]）→ 主实体结束位置概率
        # logist['pred_obj_heads']: [batch_size, seq_len, num_rel]（示例：[4,70,18]）→ 宾语开始+关系概率
        # logist['pred_obj_tails']: [batch_size, seq_len, num_rel]（示例：[4,70,18]）→ 宾语结束+关系概率
        logist = model(**inputs)
        # 1. 将主实体开始位置概率转为0/1二值标签（阈值0.5）
        # 输入：logist['pred_sub_heads'] → [4,70,1]（模型输出的概率值，0~1）
        # 输出：pred_sub_heads → [4,70,1]（0/1二值张量，1=预测为实体开始，0=非实体开始）
        pred_sub_heads = convert_score_to_zero_one(logist['pred_sub_heads'])
        # 2. 将主实体结束位置概率转为0/1二值标签（阈值0.5）
        # 输入：logist['pred_sub_tails'] → [4,70,1]（模型输出的概率值，0~1）
        # 输出：pred_sub_tails → [4,70,1]（0/1二值张量，1=预测为实体结束，0=非实体结束）
        pred_sub_tails = convert_score_to_zero_one(logist['pred_sub_tails'])
        # 3. 将主实体开始位置真实标签转为0/1二值标签（统一格式，避免标签值异常）
        # 输入：labels['sub_heads'] → [4,70]（真实标签，0/1）
        # 输出：sub_heads → [4,70]（0/1二值张量，和输入维度一致）
        sub_heads = convert_score_to_zero_one(labels['sub_heads'])
        # 4. 将主实体结束位置真实标签转为0/1二值标签
        # 输入：labels['sub_tails'] → [4,70]（真实标签，0/1）
        # 输出：sub_tails → [4,70]（0/1二值张量，和输入维度一致）
        sub_tails = convert_score_to_zero_one(labels['sub_tails'])
        # 获取当前批次的样本数量 → batch_size=4（示例）
        batch_size = inputs['input_ids'].shape[0]
        # 5. 将宾语开始+关系真实标签转为0/1二值标签
        # 输入：labels['obj_heads'] → [4,70,18]（真实标签，0/1）
        # 输出：obj_heads → [4,70,18]（0/1二值张量，和输入维度一致）
        obj_heads = convert_score_to_zero_one(labels['obj_heads'])
        # 6. 将宾语结束+关系真实标签转为0/1二值标签
        # 输入：labels['obj_tails'] → [4,70,18]（真实标签，0/1）
        # 输出：obj_tails → [4,70,18]（0/1二值张量，和输入维度一致）
        obj_tails = convert_score_to_zero_one(labels['obj_tails'])
        # 7. 将宾语开始+关系预测概率转为0/1二值标签
        # 输入：logist['pred_obj_heads'] → [4,70,18]（模型输出的概率值，0~1）
        # 输出：pred_obj_heads → [4,70,18]（0/1二值张量，1=预测为该关系下宾语开始）
        pred_obj_heads = convert_score_to_zero_one(logist['pred_obj_heads'])
        # 8. 将宾语结束+关系预测概率转为0/1二值标签
        # 输入：logist['pred_obj_tails'] → [4,70,18]（模型输出的概率值，0~1）
        # 输出：pred_obj_tails → [4,70,18]（0/1二值张量，1=预测为该关系下宾语结束）
        pred_obj_tails = convert_score_to_zero_one(logist['pred_obj_tails'])
        # 遍历批次内每个样本（逐样本计算指标，避免批次维度干扰）
        for batch_idx in range(batch_size):
            # 9. 提取当前样本的预测主实体区间
            # 输入1：pred_sub_heads[batch_idx].squeeze() → [70,1] → squeeze() → [70]（0/1二值张量）
            # 输入2：pred_sub_tails[batch_idx].squeeze() → [70,1] → squeeze() → [70]（0/1二值张量）
            # 输出：pred_subs → 列表（示例：[(1,11), (26,31)]）→ 每个元素是(主实体开始位置, 主实体结束位置)
            pred_subs = extract_sub(pred_sub_heads[batch_idx].squeeze(),
                                    pred_sub_tails[batch_idx].squeeze())
            # 10. 提取当前样本的真实主实体区间
            # 输入1：sub_heads[batch_idx].squeeze() → [70]（0/1二值张量）
            # 输入2：sub_tails[batch_idx].squeeze() → [70]（0/1二值张量）
            # 输出：true_subs → 列表（示例：[(1,11)]）→ 真实的主实体区间
            true_subs = extract_sub(sub_heads[batch_idx],
                                    sub_tails[batch_idx])
            # 11. 提取当前样本的预测宾语+关系区间
            # 输入1：pred_obj_heads[batch_idx] → [70,18]（0/1二值张量）
            # 输入2：pred_obj_tails[batch_idx] → [70,18]（0/1二值张量）
            # 输出：pred_ojbs → 列表（示例：[(0,15,20), (3,25,30)]）→ 每个元素是(关系索引, 宾语开始位置, 宾语结束位置)
            pred_ojbs = extract_obj_and_rel(pred_obj_heads[batch_idx],
                                            pred_obj_tails[batch_idx])
            # 12. 提取当前样本的真实宾语+关系区间
            # 输入1：obj_heads[batch_idx] → [70,18]（0/1二值张量）
            # 输入2：obj_tails[batch_idx] → [70,18]（0/1二值张量）
            # 输出：true_objs → 列表（示例：[(0,15,20)]）→ 真实的宾语+关系区间
            true_objs = extract_obj_and_rel(obj_heads[batch_idx],
                                            obj_tails[batch_idx])
            # ---------------------- 主实体指标更新 ----------------------
            # 累计主实体“总预测数”：pred_subs的长度 → 示例：len([(1,11)])=1
            df.loc["sub", "PRED"] += len(pred_subs)
            # 累计主实体“总真实数”：true_subs的长度 → 示例：len([(1,11)])=1
            df.loc["sub", "REAL"] += len(true_subs)
            # 统计主实体“正确预测数(TP)”：真实主实体在预测结果中则计数+1
            for true_sub in true_subs:
                if true_sub in pred_subs:
                    # 示例：true_sub=(1,11)在pred_subs中 → TP+1
                    df.loc['sub', 'TP'] += 1
            # ---------------------- 三元组指标更新 ----------------------
            # 累计三元组“总预测数”：pred_ojbs的长度 → 示例：len([(0,15,20)])=1
            df.loc["triple", "PRED"] += len(pred_ojbs)
            # 累计三元组“总真实数”：true_objs的长度 → 示例：len([(0,15,20)])=1
            df.loc["triple", "REAL"] += len(true_objs)
            # 统计三元组“正确预测数(TP)”：真实宾语+关系在预测结果中则计数+1
            for true_obj in true_objs:
                if true_obj in pred_ojbs:
                    # 示例：true_obj=(0,15,20)在pred_ojbs中 → TP+1
                    df.loc["triple", 'TP'] += 1
    # ---------------------- 计算最终评估指标 ----------------------
    # 1. 主实体指标计算（加1e-9避免分母为0）
    # 精确率(P) = 正确预测数(TP) / 总预测数(PRED) → 衡量预测结果的准确性
    df.loc["sub", "p"] = df.loc['sub', 'TP'] / (df.loc["sub", "PRED"] + 1e-9)
    # 召回率(R) = 正确预测数(TP) / 总真实数(REAL) → 衡量真实结果的覆盖度
    df.loc["sub", "r"] = df.loc['sub', 'TP'] / (df.loc["sub", "REAL"] + 1e-9)
    # F1值 = 2*P*R/(P+R) → 综合P和R的调和平均，平衡精确率和召回率
    df.loc["sub", 'f1'] = 2*df.loc["sub", "p"] * df.loc["sub", "r"] / \
        (df.loc["sub", "p"] + df.loc["sub", "r"]+1e-9)
    # 提取主实体指标（方便函数返回）
    sub_precision = df.loc["sub", "p"]   # 主实体精确率
    sub_recall = df.loc["sub", "r"]      # 主实体召回率
    sub_f1 = df.loc["sub", 'f1']         # 主实体F1值
    # 2. 三元组指标计算（逻辑同主实体）
    # 精确率(P) = 正确预测数(TP) / 总预测数(PRED)
    df.loc["triple", "p"] = df.loc['triple', 'TP'] / \
        (df.loc["triple", "PRED"] + 1e-9)
    # 召回率(R) = 正确预测数(TP) / 总真实数(REAL)
    df.loc["triple", "r"] = df.loc['triple', 'TP'] / \
        (df.loc["triple", "REAL"] + 1e-9)
    # F1值 = 2*P*R/(P+R)
    df.loc["triple", 'f1'] = 2 * df.loc["triple", "p"] * df.loc["triple",
                                                                "r"] / (df.loc["triple", "p"] + df.loc["triple", "r"] + 1e-9)
    # 提取三元组指标（方便函数返回）
    triple_precision = df.loc["triple", "p"]  # 三元组精确率
    triple_recall = df.loc["triple", "r"]     # 三元组召回率
    triple_f1 = df.loc["triple", 'f1']        # 三元组F1值
    # 返回所有评估指标：主实体P/R/F1、三元组P/R/F1、详细指标表
    return sub_precision, sub_recall, sub_f1, triple_precision, triple_recall, triple_f1, df


if __name__ == '__main__':
    conf = Config()
    model, optimizer, sheduler, device = load_model(conf)
    train_iter, dev_iter, _ = get_data()
    mode2train(model, train_iter, dev_iter, optimizer, conf)

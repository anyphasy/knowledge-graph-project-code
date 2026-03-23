# coding:utf-8
from pprint import pprint
from config import *
import torch
from random import choice
from collections import defaultdict
conf = Config()


def find_head_idx(source, target):
    # # 获取实体的开始索引位置
    len_target = len(target)
    for i in range(len(source)):
        if source[i: i+len_target] == target:
            return i
    return -1


def create_label(inner_triples, inner_input_ids, seq_len):
    # ==================== 初始化标签张量（全0） ====================
    # inner_triples：当前样本的三元组列表，示例：[{"predicate":"成立日期","object_type":"日期","subject_type":"机构","object":"2011年12月1日","subject":"北大荒投资控股有限公司"}]
    # inner_input_ids：句子token化后的ID序列，示例：[CLS, 1266, 1920, 5774, ..., 8163, 2399, 8110, 3299, 122, 3189, ..., SEP]
    # seq_len：句子总长度，示例：30（日志中张量长度对应）

    # 主实体开始位置标签（一维，长度=seq_len），初始全0 | 示例：[0.,0.,0.,...,0.]（30个0）
    inner_sub_heads, inner_sub_tails = torch.zeros(
        seq_len), torch.zeros(seq_len)  # 主实体结束位置标签（一维）
    # 宾语开始位置标签（二维：seq_len×num_rel），初始全0 | 示例：30行×18列全0矩阵（关系ID最大为17）
    inner_obj_heads = torch.zeros((seq_len, conf.num_rel))
    # 宾语结束位置标签（二维：seq_len×num_rel），初始全0 | 示例：30行×18列全0矩阵
    inner_obj_tails = torch.zeros((seq_len, conf.num_rel))
    # 主实体范围标签（一维），初始全0 | 示例：[0.,0.,0.,...,0.]（30个0）
    inner_sub_head2tail = torch.zeros(seq_len)
    # 主实体长度（避免零除），初始值1 | 示例：tensor([1.])
    inner_sub_len = torch.tensor([1], dtype=torch.float)

    # ==================== 构建主实体→(宾语+关系)映射 ====================
    # s2ro_map：字典，键=(主实体开始,结束)，值=[(宾语开始,结束,关系ID), ...] | 示例：{(1,11): [(13,18,17)]}
    s2ro_map = defaultdict(list)

    # 遍历每个三元组 | 示例：遍历{"predicate":"成立日期","object":"2011年12月1日","subject":"北大荒投资控股有限公司"}
    for inner_triple in inner_triples:
        # 主语token化（不加特殊token） | 示例："北大荒投资控股有限公司" → [1266, 1920, 5774, 2832, 6598, 2971, 5500, 3300, 7361, 1062, 1385]
        sub = conf.tokenizer(inner_triple["subject"], add_special_tokens=False)[
            'input_ids']
        # 关系名转ID | 示例："成立日期" → 17（日志中inner_triple==>的第二个值）
        predict = conf.rel_vocab.to_index(inner_triple["predicate"])
        # 宾语token化 | 示例："2011年12月1日" → [8163, 2399, 8110, 3299, 122, 3189]
        obj = conf.tokenizer(inner_triple["object"], add_special_tokens=False)[
            'input_ids']
        # 重构三元组 | 示例：([1266,1920,...1385], 17, [8163,2399,...3189])
        inner_triple = (sub, predict, obj)

        # 找主语在句子中的开始位置 | 示例：在inner_input_ids中找到"北大荒..."的起始索引 → 1（日志中sub-->的第一个值）
        sub_head_idx = find_head_idx(inner_input_ids, inner_triple[0])
        # 找宾语在句子中的开始位置 | 示例：找到"2011..."的起始索引 → 13（日志中s2ro_map里的第一个值）
        obj_head_idx = find_head_idx(inner_input_ids, inner_triple[2])

        if sub_head_idx != -1 and obj_head_idx != -1:  # 找到有效主/宾语位置
            # 计算主实体结束位置 | 示例：1 + len([1266,...1385])-1 = 11 → 主实体位置(1,11)（日志中sub-->(1,11)）
            sub = (sub_head_idx, sub_head_idx+len(inner_triple[0])-1)
            # 计算宾语结束位置 | 示例：13 + len([8163,...3189])-1 = 18 → 宾语位置(13,18)（日志中s2ro_map里的第二个值）
            obj_tail_idx = obj_head_idx + len(inner_triple[2]) - 1
            # 存入映射表 | 示例：s2ro_map[(1,11)].append((13,18,17))（日志中s2ro_map-->{(1,11): [(13,18,17)]}）
            s2ro_map[sub].append((obj_head_idx, obj_tail_idx, inner_triple[1]))

    # ==================== 生成训练标签 ====================
    if s2ro_map:  # 存在有效三元组
        # 标记所有主实体的开始/结束位置 | 示例：inner_sub_heads[1]=1.0，inner_sub_tails[11]=1.0（日志中inner_sub_heads-->[0.,1.,0.,...]）
        for sub in s2ro_map.keys():  # 遍历所有主实体位置 | 示例：sub=(1,11)
            # 主实体开始位置标1 | 示例：inner_sub_heads[1] = 1.0（日志中inner_sub_heads的第二个值为1.）
            inner_sub_heads[sub[0]] = 1
            # 主实体结束位置标1 | 示例：inner_sub_tails[11] = 1.0
            inner_sub_tails[sub[1]] = 1

        # 随机选一个主实体作为训练目标 | 示例：从{(1,11)}中选 → (1,11)
        sub_head_idx, sub_tail_idx = choice(list(s2ro_map.keys()))
        # 标记选中主实体的完整范围 | 示例：inner_sub_head2tail[1:12] = 1.0（位置1-11全为1）
        inner_sub_head2tail[sub_head_idx: sub_tail_idx+1] = 1
        # 计算主实体长度 | 示例：11+1-1 = 11 → inner_sub_len = tensor([11.])
        inner_sub_len = torch.tensor(
            [sub_tail_idx+1-sub_head_idx], dtype=torch.float)

        # 标记选中主实体对应的宾语+关系 | 示例：遍历[(13,18,17)]
        for ro in s2ro_map.get((sub_head_idx, sub_tail_idx), []):
            # 宾语开始位置+关系标1 | 示例：inner_obj_heads[13][17] = 1.0（日志中关系ID=17）
            inner_obj_heads[ro[0]][ro[2]] = 1
            # 宾语结束位置+关系标1 | 示例：inner_obj_tails[18][17] = 1.0
            inner_obj_tails[ro[1]][ro[2]] = 1

    # 返回所有标签 | 示例：返回(11., [0.,1.,...,1.], [0.,1.,0.,...], [0.,0.,...,1.], 30×18矩阵, 30×18矩阵)
    return inner_sub_len, inner_sub_head2tail, inner_sub_heads, inner_sub_tails, inner_obj_heads, inner_obj_tails


def collate_fn(batch):
    # batch：DataLoader返回的批次数据 → 格式：[(text1, spo_list1), (text2, spo_list2), ..., (textN, spo_listN)]
    # 示例：batch = [("北大荒投资控股有限公司于2011年...", [{"subject":"北大荒...","predicate":"成立日期","object":"2011年..."}]), ...]

    # 1. 拆分批次数据：提取所有文本和对应的三元组列表
    text_list = [data[0] for data in batch]  # 所有样本的文本 → 列表，长度=batch_size（如4）
    # 所有样本的spo_list → 列表，长度=batch_size（如4）
    triple = [data[1] for data in batch]

    # 2. 批量token化：按批次内最长句子padding，返回字典（含input_ids/attention_mask等）
    # text_list → 批量编码后：text["input_ids"] = [[CLS, token1, ..., SEP, 0, 0], ...]（长度=batch_size，每个元素长度=seq_len）
    # 示例：batch_size=4，最长句子长度=67 → text["input_ids"]形状：[4,67]
    text = conf.tokenizer.batch_encode_plus(text_list, padding=True)

    # 3. 获取批次基础信息
    batch_size = len(text["input_ids"])  # 批次大小 → 示例：4
    seq_len = len(text["input_ids"][0])  # 批次内统一序列长度（padding后）→ 示例：67

    # 4. 初始化空列表：存储每个样本的标签张量（后续stack成批次张量）
    sub_heads = []       # 主实体开始位置标签 → 每个元素是[seq_len]的张量，长度=batch_size
    sub_tails = []       # 主实体结束位置标签 → 每个元素是[seq_len]的张量，长度=batch_size
    obj_heads = []       # 宾语开始位置+关系标签 → 每个元素是[seq_len, num_rel]的张量，长度=batch_size
    obj_tails = []       # 宾语结束位置+关系标签 → 每个元素是[seq_len, num_rel]的张量，长度=batch_size
    sub_len = []         # 主实体长度 → 每个元素是[1]的张量，长度=batch_size
    sub_head2tail = []   # 主实体范围掩码 → 每个元素是[seq_len]的张量，长度=batch_size

    # 5. 遍历每个样本，生成标签张量
    for batch_index in range(batch_size):  # 遍历批次内每个样本（示例：0~3）
        # 5.1 提取当前样本的token ID序列 → 形状：[seq_len]（示例：[67]）
        inner_input_ids = text["input_ids"][batch_index]
        # 5.2 提取当前样本的三元组列表（spo_list）→ 示例：[{"subject":"北大荒...","predicate":"成立日期","object":"2011年..."}]
        inner_triples = triple[batch_index]

        # 5.3 调用create_label生成当前样本的所有标签
        # 输入：inner_triples（三元组）、inner_input_ids（[67]）、seq_len（67）
        # 输出：(sub_len[1], sub_head2tail[67], sub_heads[67], sub_tails[67], obj_heads[67,18], obj_tails[67,18])
        results = create_label(inner_triples, inner_input_ids, seq_len)

        # 5.4 将当前样本的标签添加到列表中
        sub_len.append(results[0])          # 主实体长度 → 列表元素：tensor([11.])（示例）
        # 主实体范围掩码 → 列表元素：tensor([0,1,1,...,0])（[67]）
        sub_head2tail.append(results[1])
        # 主实体开始标签 → 列表元素：tensor([0,1,0,...,0])（[67]）
        sub_heads.append(results[2])
        # 主实体结束标签 → 列表元素：tensor([0,0,...,1,0])（[67]）
        sub_tails.append(results[3])
        # 宾语开始+关系标签 → 列表元素：tensor([[0,...],[1,...],...])（[67,18]）
        obj_heads.append(results[4])
        # 宾语结束+关系标签 → 列表元素：tensor([[0,...],[0,...],...])（[67,18]）
        obj_tails.append(results[5])

    # 6. 转换为批次张量（stack沿新维度拼接，适配模型输入），并移到指定设备（GPU/CPU）
    # 6.1 输入张量：input_ids（token ID）、mask（attention掩码）
    # 形状：[batch_size, seq_len] → 示例：[4,67]
    input_ids = torch.tensor(text["input_ids"], device=conf.device)
    # 形状：[batch_size, seq_len] → 示例：[4,67]（1=有效token，0=padding）
    mask = torch.tensor(text["attention_mask"], device=conf.device)

    # 6.2 标签张量：stack拼接列表为批次张量（新增第0维=batch_size）
    # 形状：[batch_size, seq_len] → 示例：[4,67]
    sub_heads = torch.stack(sub_heads).to(conf.device)
    # 形状：[batch_size, seq_len] → 示例：[4,67]
    sub_tails = torch.stack(sub_tails).to(conf.device)
    # 形状：[batch_size, 1] → 示例：[4,1]
    sub_len = torch.stack(sub_len).to(conf.device)
    sub_head2tail = torch.stack(sub_head2tail).to(
        conf.device)  # 形状：[batch_size, seq_len] → 示例：[4,67]
    # 形状：[batch_size, seq_len, num_rel] → 示例：[4,67,18]
    obj_heads = torch.stack(obj_heads).to(conf.device)
    # 形状：[batch_size, seq_len, num_rel] → 示例：[4,67,18]
    obj_tails = torch.stack(obj_tails).to(conf.device)

    # 7. 封装输入和标签为字典（方便模型前向传播调用）
    inputs = {
        'input_ids': input_ids,       # [4,67] → 模型输入的token ID
        'mask': mask,                 # [4,67] → attention掩码
        'sub_head2tail': sub_head2tail,  # [4,67] → 主实体范围掩码（用于聚合主实体向量）
        'sub_len': sub_len            # [4,1] → 主实体长度（用于平均聚合向量）
    }
    labels = {
        'sub_heads': sub_heads,       # [4,67] → 主实体开始位置真实标签
        'sub_tails': sub_tails,       # [4,67] → 主实体结束位置真实标签
        'obj_heads': obj_heads,       # [4,67,18] → 宾语开始+关系真实标签
        'obj_tails': obj_tails        # [4,67,18] → 宾语结束+关系真实标签
    }

    # 返回模型输入和标签 → 供train_step/val_step调用
    return inputs, labels



def extract_sub(pred_sub_heads, pred_sub_tails):
    '''
    从预测的主实体开始/结束位置中，提取有效主实体区间
    :param pred_sub_heads: 模型预测出的主实体开头位置 → shape: [seq_len]（示例：[200]）
    :param pred_sub_tails: 模型预测出的主实体尾部位置 → shape: [seq_len]（示例：[200]）
    :return: subs列表里面对应的所有实体【head, tail】→ 示例：[(1,11), (26,31)]
    '''
    subs = []  # 存储有效主实体区间的列表
    # 统计预测出所有值为1的元素索引位置
    # torch.arange(0, len(pred_sub_heads)) → 生成位置索引 [0,1,...,199]（shape:[200]）
    # [pred_sub_heads == 1] → 布尔掩码，筛选出值为1的位置 → heads: [num_sub]（示例：[1,26]）
    heads = torch.arange(0, len(pred_sub_heads), device=conf.device)[pred_sub_heads == 1]
    # tails: [num_sub] → 筛选出主实体结束位置的索引（示例：[11,31]）
    tails = torch.arange(0, len(pred_sub_tails), device=conf.device)[pred_sub_tails == 1]
    
    # 配对开始和结束位置，过滤无效区间
    for head, tail in zip(heads, tails):
        if tail >= head:  # 结束位置必须≥开始位置（否则是无效实体）
            # 张量转Python整数，存入列表 → (1,11) 代表主实体从第1位到第11位
            subs.append((head.item(), tail.item()))
    return subs  # 返回所有有效主实体区间


def extract_obj_and_rel(obj_heads, obj_tails):
    '''
    从预测的宾语+关系矩阵中，提取每个关系下的有效宾语区间
    :param obj_heads: 模型预测出的从实体开头位置以及关系类型 → shape: [seq_len, num_rel]（示例：[200,18]）
    :param obj_tails: 模型预测出的从实体尾部位置以及关系类型 → shape: [seq_len, num_rel]（示例：[200,18]）
    :return: obj_and_rels：元素形状：(rel_index, start_index, end_index) → 示例：[(0,15,20), (3,25,30)]
    '''
    # 转置：把[seq_len, num_rel] → [num_rel, seq_len]（示例：[18,200]）
    # 目的：按“关系维度”遍历，每个关系对应一列宾语位置
    obj_heads = obj_heads.T  # shape: [18,200]
    obj_tails = obj_tails.T  # shape: [18,200]
    
    rel_count = obj_heads.shape[0]  # 关系总数 → 18
    obj_and_rels = []  # 存储（关系索引，宾语开始，宾语结束）的列表

    # 遍历每个关系（0~17）
    for rel_index in range(rel_count):
        # 取出当前关系下的宾语开始/结束位置 → shape: [200]
        obj_head = obj_heads[rel_index]  # 第rel_index个关系的宾语开始位置
        obj_tail = obj_tails[rel_index]  # 第rel_index个关系的宾语结束位置
        
        # 复用extract_sub函数，提取当前关系下的有效宾语区间 → 示例：[(15,20)]
        objs = extract_sub(obj_head, obj_tail)
        
        # 如果当前关系下有有效宾语，存入列表
        if objs:
            for obj in objs:
                start_index, end_index = obj
                # 格式：(关系索引, 宾语开始位置, 宾语结束位置)
                obj_and_rels.append((rel_index, start_index, end_index))
    return obj_and_rels  # 返回所有关系下的有效宾语区间


def convert_score_to_zero_one(tensor):
    '''
    以0.5为阈值，将模型预测的概率值（0~1）转为0/1标签
    :param tensor: 模型输出的概率张量 → 支持多种形状：
                   - 主实体：[batch_size, seq_len, 1] 或 [seq_len]
                   - 宾语：[batch_size, seq_len, num_rel] 或 [seq_len, num_rel]
    :return: 0/1二值张量 → 形状和输入完全一致
    '''
    tensor[tensor >= 0.5] = 1  # 概率≥0.5 → 判定为1（实体位置）
    tensor[tensor < 0.5] = 0   # 概率<0.5 → 判定为0（非实体位置）
    return tensor

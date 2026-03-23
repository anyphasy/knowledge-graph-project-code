# coding:utf-8
import json  # 导入json模块，用于读取关系字典
import torch  # 导入PyTorch，用于张量操作
import sys
import os
current_dir = os.path.dirname(os.path.abspath(__file__))
# 导入CasRel模型类（核心模型）
from model.CasrelModel import *
# 导入数据处理工具函数（如0/1转换、实体提取等）
from utils.process import *
# 初始化配置类（包含tokenizer、rel_dict_path等配置）
conf = Config()

# 加载预训练模型：读取模型参数，初始化模型实例
def load_model(model_path):
    '''
    :param model_path: 模型参数文件路径 → 示例：'./save_model/last_model_old.pth'
    :return: 加载好参数的CasRel模型实例
    '''
    # 初始化CasRel模型（传入配置）
    model = Casrel(conf)
    # 输入：model_path（字符串）→ 输出：模型参数字典（state_dict）
    # 加载模型参数：map_location='cpu'适配CPU推理，strict=False兼容参数微小差异
    model.load_state_dict(torch.load(model_path, map_location='cpu'), strict=False)
    return model

# 构建单样本推理输入：文本编码→预测主实体→生成sub_head2tail/sub_len
def get_inputs(sample, model):
    '''
    获取样本的模型输入（基础输入+主实体信息）
    :param sample: 原始文本样本 → 示例："《人间》是王菲演唱歌曲"
    :param model: CasRel模型实例
    :return: inputs（模型输入字典）、model（模型实例）
    '''
    # 打印原始样本（调试用，查看输入文本）
    print(f'sample--》{sample}')  # 输出：sample--》《人间》是王菲演唱歌曲
    
    # 1. tokenizer编码文本：分词+转ID+生成attention_mask
    # 输入：sample（字符串，"《人间》是王菲演唱歌曲"）
    # 输出：text（字典）→ {'input_ids':[13], 'attention_mask':[13], 'token_type_ids':[13]}
    # 王菲案例input_ids：[101, 517, 782, 7313, 518, 3221, 4374, 5838, 4028, 1548, 3625, 3289, 102]
    text = conf.tokenizer(sample)
    print(f'text--》{text}')  # 输出编码后的字典
    
    # 2. 构建基础输入张量（增加batch维度，适配模型输入）
    # 输入：text['input_ids']（列表，长度13）
    # 输出：input_ids（张量）→ [1, 13]（batch_size=1，seq_len=13）
    input_ids = torch.tensor([text['input_ids']]) # [1, 13]
    # 输入：text['attention_mask']（列表，长度13）
    # 输出：mask（张量）→ [1, 13]（注意力掩码，1=有效token）
    mask = torch.tensor([text['attention_mask']]) # [1, 13]
    
    # 获取序列长度（编码后的token数量）→ 王菲案例：13
    seq_len = len(text["input_ids"])
    
    # 3. 初始化主实体掩码（全0，后续填充主实体位置）
    # 输入：seq_len（整数，13）
    # 输出：inner_sub_head2tail（张量）→ [13]（全0浮点张量）
    inner_sub_head2tail = torch.zeros(seq_len)
    print(f'inner_sub_head2tail--》{inner_sub_head2tail}')  # 输出：tensor([0.,0.,...,0.])
    
    # 初始化主实体长度（默认值1，浮点型）
    # 输入：[1]（列表）、dtype=torch.float
    # 输出：inner_sub_len（张量）→ [1]（浮点张量）
    inner_sub_len = torch.tensor([1], dtype=torch.float)
    
    # 4. 预测主实体位置（推理模式，禁用梯度）
    model.eval()  # 模型切换到评估模式（关闭Dropout/BatchNorm）
    with torch.no_grad():  # 禁用梯度计算，加速推理
        # 4.1 BERT编码文本
        # 输入：input_ids（[1,13]）、mask（[1,13]）
        # 输出：encode_text（张量）→ [1, 13, 768]（batch_size, seq_len, bert_dim）
        encode_text = model.get_encoded_text(input_ids, mask)
        # 4.2 预测主实体开始/结束位置概率
        # 输入：encode_text（[1,13,768]）
        # 输出：pred_sub_heads（[1,13,1]）、pred_sub_tails（[1,13,1]）→ 概率值0~1
        pred_sub_heads, pred_sub_tails = model.get_subs(encode_text)
    
    # 5. 概率转0/1标签（阈值0.5）
    # 输入：pred_sub_heads（张量，[1,13,1]，概率值0~1）
    # 输出：pred_sub_heads（张量，[1,13,1]，0/1二值）
    pred_sub_heads = convert_score_to_zero_one(pred_sub_heads)
    # 输入：pred_sub_tails（张量，[1,13,1]，概率值0~1）
    # 输出：pred_sub_tails（张量，[1,13,1]，0/1二值）
    pred_sub_tails = convert_score_to_zero_one(pred_sub_tails)
    
    # 6. 提取主实体区间：压缩维度→[13]，筛选1的位置→配对
    # 输入1：pred_sub_heads.squeeze()（张量，[13]，0/1二值）
    # 输入2：pred_sub_tails.squeeze()（张量，[13]，0/1二值）
    # 输出：pred_subs（列表）→ [(2, 3)]（主实体"人间"在token索引2~3）
    pred_subs = extract_sub(pred_sub_heads.squeeze(), pred_sub_tails.squeeze())
    
    # 7. 若预测到主实体，更新掩码和长度
    if pred_subs:
        sub_head_idx = pred_subs[0][0]  # 主实体开始索引 → 王菲案例：2
        sub_tail_idx = pred_subs[0][1]  # 主实体结束索引 → 王菲案例：3
        # 输入：inner_sub_head2tail（[13]）、sub_head_idx:sub_tail_idx+1（切片2:4）
        # 输出：inner_sub_head2tail（[13]）→ 索引2~3设为1，其余0
        inner_sub_head2tail[sub_head_idx: sub_tail_idx+1] = 1
        # 输入：[sub_tail_idx+1-sub_head_idx]（列表，值为2）、dtype=torch.float
        # 输出：inner_sub_len（张量）→ [2]（浮点张量）
        inner_sub_len = torch.tensor([sub_tail_idx+1-sub_head_idx], dtype=torch.float)
    
    # 8. 增加batch维度，适配模型输入
    # 输入：inner_sub_len（[1]）
    # 输出：sub_len（[1, 1]）→ 增加batch维度
    sub_len = inner_sub_len.unsqueeze(0) # [1, 1]（batch_size=1）
    # 输入：inner_sub_head2tail（[13]）
    # 输出：sub_head2tail（[1, 13]）→ 增加batch维度
    sub_head2tail = inner_sub_head2tail.unsqueeze(0) # [1, 13]（batch_size=1）
    
    # 封装所有输入参数
    inputs = {
        'input_ids': input_ids,        # [1,13] → token ID张量
        'mask': mask,                  # [1,13] → 注意力掩码
        'sub_head2tail': sub_head2tail,# [1,13] → 主实体掩码（1=主实体token）
        'sub_len': sub_len             # [1,1] → 主实体长度
    }
    return inputs, model

# 模型推理核心函数：输入文本→预测SPO三元组（主语-谓语-宾语）
def model2predict(sample, model):
    '''
    :param sample: 原始文本 → 示例："《人间》是王菲演唱歌曲"
    :param model: 加载好的CasRel模型
    :return: 推理结果字典 → {'text': 文本, 'spo_list': [{'subject':主语, 'predicate':关系, 'object':宾语}]}
    '''
    # 1. 读取关系字典（id→关系名称）
    # 输入：conf.rel_dict_path（字符串，关系字典路径）
    # 输出：id2rel（字典）→ 示例：{"6":"歌手", ...}
    with open(conf.rel_dict_path, 'r', encoding='utf-8') as fr:
        id2rel = json.load(fr)
    
    # 2. 构建模型输入（基础输入+主实体信息）
    # 输入：sample（字符串）、model（模型实例）
    # 输出：inputs（字典）、model（模型实例）
    inputs, model = get_inputs(sample, model)
    
    # 3. 模型前向传播，获取完整预测结果
    # 输入：inputs（字典，包含input_ids/mask/sub_head2tail/sub_len）
    # 输出：logist（字典）→ 包含主实体/宾语+关系的预测概率
    # logist['pred_sub_heads']: [1,13,1]、logist['pred_obj_heads']: [1,13,18]
    logist = model(**inputs)
    
    # 4. 将预测概率转为0/1标签（阈值0.5）
    # 输入：logist['pred_sub_heads']（张量，[1,13,1]，概率值0~1）
    # 输出：pred_sub_heads（张量，[1,13,1]，0/1二值）
    pred_sub_heads = convert_score_to_zero_one(logist['pred_sub_heads'])
    # 输入：logist['pred_sub_tails']（张量，[1,13,1]，概率值0~1）
    # 输出：pred_sub_tails（张量，[1,13,1]，0/1二值）
    pred_sub_tails = convert_score_to_zero_one(logist['pred_sub_tails'])
    # 输入：logist['pred_obj_heads']（张量，[1,13,18]，概率值0~1）
    # 输出：pred_obj_heads（张量，[1,13,18]，0/1二值）
    pred_obj_heads = convert_score_to_zero_one(logist['pred_obj_heads'])
    # 输入：logist['pred_obj_tails']（张量，[1,13,18]，概率值0~1）
    # 输出：pred_obj_tails（张量，[1,13,18]，0/1二值）
    pred_obj_tails = convert_score_to_zero_one(logist['pred_obj_tails'])
    
    # 初始化结果字典和SPO列表
    new_dict = {}
    spo_list = []
    
    # 5. 解析token ID，转回原始token（用于拼接实体文本）
    # 输入：inputs["input_ids"][0]（张量，[13]）
    # 输出：ids（张量）→ [13]（取出batch维度）
    ids = inputs["input_ids"][0]  # [13] → 王菲案例：[101,517,782,...102]
    # 输入：ids（张量，[13]）
    # 输出：token_list（列表）→ 王菲案例：['[CLS]', '《', '人', '间', '》', '是', '王', '菲', '演', '唱', '歌', '曲', '[SEP]']
    token_list = conf.tokenizer.convert_ids_to_tokens(ids)
    sentence = sample  # 原始文本，替代拼接token（避免[CLS]/[SEP]干扰）
    
    # 6. 提取主实体区间（压缩batch维度）
    # 输入1：pred_sub_heads[0].squeeze()（张量，[13]，0/1二值）
    # 输入2：pred_sub_tails[0].squeeze()（张量，[13]，0/1二值）
    # 输出：pred_subs（列表）→ [(2, 3)]（token索引2~3："人"+"间"="人间"）
    pred_subs = extract_sub(pred_sub_heads[0].squeeze(), pred_sub_tails[0].squeeze())
    
    # 7. 提取宾语+关系区间（压缩batch维度）
    # 输入1：pred_obj_heads[0]（张量，[13,18]，0/1二值）
    # 输入2：pred_obj_tails[0]（张量，[13,18]，0/1二值）
    # 输出：pred_objs（列表）→ [(6, 6, 7)]（6=关系ID，6~7=宾语token索引）
    pred_objs = extract_obj_and_rel(pred_obj_heads[0], pred_obj_tails[0])
    
    # 8. 无预测结果时返回空字典
    if len(pred_subs) == 0 or len(pred_objs) == 0:
        print('没有识别出结果')
        return {}
    
    # 9. 处理主实体/宾语数量不匹配（主实体重复填充）
    # 输入：pred_subs（列表）、len(pred_objs)（整数）
    # 输出：pred_subs（列表）→ 重复至与pred_objs长度一致
    if len(pred_objs) > len(pred_subs):
        pred_subs = pred_subs*len(pred_objs)
    
    # 10. 遍历主实体和宾语+关系，拼接SPO三元组
    for sub, rel_obj in zip(pred_subs, pred_objs):
        sub_spo = {}  # 存储单个SPO三元组
        sub_head_idx, sub_tail_idx = sub  # 主实体索引 → 王菲案例：2,3
        
        # 拼接主实体文本
        # 输入：token_list[sub_head_idx: sub_tail_idx+1]（列表，['人','间']）
        # 输出：sub_str（字符串）→ "人间"
        sub_str = ''.join(token_list[sub_head_idx: sub_tail_idx+1])
        if '[PAD]' in sub_str:  # 过滤padding干扰
            continue
        sub_spo["subject"] = sub_str  # 王菲案例："人间"
        
        # 解析关系和宾语
        # 输入：id2rel（字典）、str(rel_obj[0])（字符串，"6"）
        # 输出：relation（字符串）→ "歌手"
        relation = id2rel[str(rel_obj[0])]
        obj_head, obj_tail = rel_obj[1], rel_obj[2]  # 宾语索引 → 王菲案例：6,7
        
        # 拼接宾语文本
        # 输入：token_list[obj_head: obj_tail + 1]（列表，['王','菲']）
        # 输出：obj_str（字符串）→ "王菲"
        obj_str = ''.join(token_list[obj_head: obj_tail + 1])
        if '[PAD]' in obj_str:  # 过滤padding干扰
            continue
        
        # 填充关系和宾语
        sub_spo['predicate'] = relation  # 王菲案例："歌手"
        sub_spo['object'] = obj_str      # 王菲案例："王菲"
        
        # 添加到SPO列表
        # 输入：spo_list（列表）、sub_spo（字典）
        # 输出：spo_list（列表）→ 新增一个SPO字典
        spo_list.append(sub_spo)
    
    # 封装最终结果
    # 输入：sentence（字符串）、spo_list（列表）
    # 输出：new_dict（字典）→ 包含文本和SPO列表
    new_dict['text'] = sentence  # 原始文本 → 王菲案例："《人间》是王菲演唱歌曲"
    new_dict['spo_list'] = spo_list  # SPO列表 → 王菲案例：[{'subject':'人间','predicate':'歌手','object':'王菲'}]
    return new_dict

# 主函数：加载模型→执行推理→打印结果
if __name__ == '__main__':
    # 测试样本1（王菲案例）：
    # sample = "《人间》是王菲演唱歌曲"
    # 测试样本2（红海大漠案例）：
    sample = '《红海大漠》是中国青年出版社出版的图书，作者是梁子'
    
    # 模型参数路径
    # model_path = os.path.join(current_dir, 'save_model/my_last_model.pth')
    model_path = os.path.join(current_dir, 'save_model/last_model_old.pth')#用老师的
    
    # 加载模型
    # 输入：model_path（字符串）
    # 输出：model（模型实例）
    model = load_model(model_path)
    print(f'model--》{model}')  # 打印模型实例，确认加载成功
    
    # 执行推理
    # 输入：sample（字符串）、model（模型实例）
    # 输出：result（字典）→ 推理结果
    result = model2predict(sample, model)
    
    # 打印推理结果
    print(result)
    # 王菲案例输出：
    # {'text': '《人间》是王菲演唱歌曲', 'spo_list': [{'subject': '人间', 'predicate': '歌手', 'object': '王菲'}]}
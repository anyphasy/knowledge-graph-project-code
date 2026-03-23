# coding:utf-8
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import BertModel, AdamW
import torch.optim as optim
from config import *
from utils.data_loader import *

conf = Config()
# 定义Casrel模型类（实体关系抽取核心模型）


class Casrel(nn.Module):
    def __init__(self, conf):
        super().__init__()
        # 加载bert预训练模型（输出维度=conf.bert_dim=768）
        self.bert = BertModel.from_pretrained(conf.bert_path)
        # 定义第一个全连接层：识别主实体的开始位置
        # 输入：768维token向量 → 输出：1维概率值（是否是主实体开始）
        self.sub_heads_linear = nn.Linear(conf.bert_dim, 1)
        # 定义第二个全连接层：识别主实体的结束位置
        # 输入：768维token向量 → 输出：1维概率值（是否是主实体结束）
        self.sub_tails_linear = nn.Linear(conf.bert_dim, 1)
        # 定义第三个全连接层：识别客实体的开始位置及对应的关系
        # 输入：768维token向量 → 输出：18维概率值（每个关系下是否是宾语开始）
        self.obj_heads_linear = nn.Linear(conf.bert_dim, conf.num_rel)
        # 定义第四个全连接层：识别客实体的结束位置及对应的关系
        # 输入：768维token向量 → 输出：18维概率值（每个关系下是否是宾语结束）
        self.obj_tails_linear = nn.Linear(conf.bert_dim, conf.num_rel)

    def get_encoded_text(self, input_ids, mask):
        # 得到bert模型编码之后的结果（取last_hidden_state，保留每个token的向量）
        # input_ids: [batch_size, seq_len]（示例：[4,67]）
        # mask: [batch_size, seq_len]（示例：[4,67]）
        # encoded_text: [batch_size, seq_len, bert_dim] → 示例：[4,67,768]
        encoded_text = self.bert(input_ids, attention_mask=mask)[0]
        return encoded_text

    def get_subs(self, encoded_text):
        # 预测主实体的开始/结束位置（通过sigmoid转换为0~1概率）
        # encoded_text: [4,67,768]
        # sub_heads: [4,67,1] → 每个token是主实体开始的概率
        sub_heads = torch.sigmoid(self.sub_heads_linear(encoded_text))
        # sub_tails: [4,67,1] → 每个token是主实体结束的概率
        sub_tails = torch.sigmoid(self.sub_tails_linear(encoded_text))
        return sub_heads, sub_tails

    def get_objs_for_specific_sub(self, sub_head2tail, sub_len, encoded_text):
        '''
        将subject实体信息融合原始句子中：将主实体字向量实现平均，然后加在当前句子的每一个字向量上，进行计算
        :param sub_head2tail:shape-->【4，1, 67】 → 主实体范围掩码（1=主实体token）
        :param sub_len:shape--->[4,1] → 每个样本的主实体长度
        :param encoded_text:.shape[4，67，768] → BERT编码后的token向量
        :return:
            pred_obj_heads-->shape [4,67,18] → 每个token在各关系下是宾语开始的概率
            pre_obj_tails-->shape [4,67,18] → 每个token在各关系下是宾语结束的概率
        '''
        # 筛选出主实体的bert编码后的信息（矩阵乘法求和）
        # sub_head2tail[4,1,67] × encoded_text[4,67,768] → sub[4,1,768]
        sub = torch.matmul(sub_head2tail, encoded_text)

        # 需要将上一步骤sub主实体的信息进行平均（避免token数多导致值过大）
        # sub_len[4,1] → unsqueeze(1) → [4,1,1]（适配sub的维度）
        sub_len = sub_len.unsqueeze(1)
        # sub_avg[4,1,768] → 主实体所有token向量的平均值
        sub_avg = sub / sub_len

        # 将平均之后的sub信息和原始的bert编码后的信息进行融合（广播机制）
        # sub_avg[4,1,768] 广播到 [4,67,768] + encoded_text[4,67,768] → 每个token融合主实体语义
        encoded_text = sub_avg + encoded_text  # 输出shape: [4, 67, 768]

        # 预测客实体的开始位置及关系（sigmoid转概率）
        # obj_heads: [4, 67, 18] → 每个token在18个关系下是宾语开始的概率
        obj_heads = torch.sigmoid(self.obj_heads_linear(encoded_text))
        # 预测客实体的结束位置及关系（sigmoid转概率）
        # obj_tails: [4, 67, 18] → 每个token在18个关系下是宾语结束的概率
        obj_tails = torch.sigmoid(self.obj_tails_linear(encoded_text))
        return obj_heads, obj_tails

    def forward(self, input_ids, mask, sub_head2tail, sub_len):
        # 模型前向传播：输入→编码→主实体预测→宾语+关系预测
        # input_ids: [batch_size, seq_len] → 示例：[4, 67]
        # mask: [batch_size, seq_len] → 示例：[4, 67]
        # sub_head2tail: [batch_size, seq_len] → 示例：[4, 67]
        # sub_len: [batch_size, 1] → 示例：[4, 1]

        # 1.得到bert模型编码之后的结果
        # encoded_text: [batch_size, seq_len, bert_dim] → 示例：[4, 67, 768]
        encoded_text = self.get_encoded_text(input_ids, mask)

        # 2.基于bert模型编码之后的结果，预测主实体的开始和结束位置
        # sub_heads_pred/sub_tails_pred: [batch_size, seq_len, 1] → 示例：[4, 67, 1]
        sub_heads_pred,  sub_tails_pred = self.get_subs(encoded_text)

        # 3. 基于bert编码结果+主实体信息，预测客实体+关系（先扩展sub_head2tail维度）
        # sub_head2tail[4,67] → unsqueeze(1) → [4, 1, 67]（适配矩阵乘法维度）
        sub_head2tail = sub_head2tail.unsqueeze(1)
        # obj_heads_pred: [4,67,18]、obj_tails_pred: [4,67,18]
        obj_heads_pred, obj_tails_pred = self.get_objs_for_specific_sub(
            sub_head2tail, sub_len, encoded_text)

        # 封装预测结果（供损失计算/推理使用）
        result_dict = {
            # 主实体开始位置预测概率 → shape: [4,67,1] → 每个token是主实体开始的概率（0~1），用于loss计算/推理提取主实体
            'pred_sub_heads': sub_heads_pred,
            # 主实体结束位置预测概率 → shape: [4,67,1] → 每个token是主实体结束的概率（0~1），用于loss计算/推理提取主实体
            'pred_sub_tails': sub_tails_pred,
            # 宾语开始位置+关系预测概率 → shape: [4,67,18] → 每个token在18个关系下是宾语开始的概率（0~1），用于loss计算/推理提取宾语+关系
            'pred_obj_heads': obj_heads_pred,
            # 宾语结束位置+关系预测概率 → shape: [4,67,18] → 每个token在18个关系下是宾语结束的概率（0~1），用于loss计算/推理提取宾语+关系
            'pred_obj_tails': obj_tails_pred,
            # Attention掩码 → shape: [4,67] → 1=有效token，0=padding，用于loss计算时过滤padding位置的无效损失
            'mask': mask
        }
        return result_dict

    def compute_loss(self,
                     pred_sub_heads, pred_sub_tails,
                     pred_obj_heads, pred_obj_tails,
                     mask,
                     sub_heads, sub_tails,
                     obj_heads, obj_tails):
        '''
        计算损失
        :param pred_sub_heads:[16, 200, 1] → 预测的主实体开始位置概率
        :param pred_sub_tails:[16, 200, 1] → 预测的主实体结束位置概率
        :param pred_obj_heads:[16, 200, 18] → 预测的宾语开始位置+关系概率
        :param pred_obj_tails:[16, 200, 18] → 预测的宾语结束位置+关系概率
        :param mask: shape-->[16, 200] → padding掩码（1=有效token，0=padding）
        :param sub_heads: shape-->[16, 200] → 真实主实体开始位置标签（0/1）
        :param sub_tails: shape-->[16, 200] → 真实主实体结束位置标签（0/1）
        :param obj_heads: shape-->[16, 200, 18] → 真实宾语开始位置+关系标签（0/1）
        :param obj_tails: shape-->[16, 200, 18] → 真实宾语结束位置+关系标签（0/1）
        :return: 总损失 → 标量
        '''
        # 1. 获取关系类别的总数 → rel_count=18（对应obj_heads最后一维）
        rel_count = obj_heads.size(-1)  # 取值：18

        # 2.对mask矩阵进行维度扩展+重复：适配宾语损失的维度
        # mask: [16,200] → unsqueeze(-1) → [16,200,1] → repeat后 → [16,200,18]
        # rel_mask.shape: [16,200,18]
        rel_mask = mask.unsqueeze(-1).repeat(1, 1, rel_count)

        # 3. 计算主实体开始位置预测的损失值
        # pred_sub_heads[16,200,1] → loss函数内squeeze→[16,200]，和sub_heads[16,200]计算BCELoss
        loss1 = self.loss(pred_sub_heads, sub_heads, mask)  # loss1: 标量

        # 4. 计算主实体结束位置预测的损失值
        # pred_sub_tails[16,200,1] → loss函数内squeeze→[16,200]，和sub_tails[16,200]计算BCELoss
        loss2 = self.loss(pred_sub_tails, sub_tails, mask)  # loss2: 标量

        # 5. 计算客实体开始位置及关系预测的损失值
        # pred_obj_heads[16,200,18] → loss函数内squeeze→[16,200,18]，和obj_heads[16,200,18]计算BCELoss
        loss3 = self.loss(pred_obj_heads, obj_heads, rel_mask)  # loss3: 标量

        # 6. 计算客实体结束位置及关系预测的损失值
        # pred_obj_tails[16,200,18] → loss函数内squeeze→[16,200,18]，和obj_tails[16,200,18]计算BCELoss
        loss4 = self.loss(pred_obj_tails, obj_tails, rel_mask)  # loss4: 标量

        # 总损失 = 主实体开始+结束 + 宾语开始+结束（含关系）
        return loss1+loss2+loss3+loss4  # 总损失：标量

    def loss(self, pred, gold, mask):
        # 压缩最后一维：适配gold的维度
        # 情况1（主实体）：pred[16,200,1] → squeeze(-1) → [16,200]
        # 情况2（宾语）：pred[16,200,18] → squeeze(-1) → [16,200,18]（最后一维是18，squeeze无变化）
        # 主实体pred.shape:[16,200]；宾语pred.shape:[16,200,18]
        pred = pred.squeeze(-1)

        # 使用BCELoss计算逐位置损失（reduction='none' → 保留每个位置的损失值，不平均）
        # 主实体：pred[16,200] vs gold[16,200] → tmp_loss.shape:[16,200]
        # 宾语：pred[16,200,18] vs gold[16,200,18] → tmp_loss.shape:[16,200,18]
        tmp_loss = nn.BCELoss(reduction='none')(pred, gold)  # 逐位置损失，未加权

        # 用mask掩码过滤padding位置的损失（只计算有效token的损失）
        # 主实体：tmp_loss[16,200] * mask[16,200] → [16,200]
        # 宾语：tmp_loss[16,200,18] * rel_mask[16,200,18] → [16,200,18]
        # torch.sum(...) → 所有有效位置的损失求和；torch.sum(mask) → 有效token总数
        # 最终：总有效损失 / 有效token数 → 平均损失（避免padding影响）
        los = torch.sum(tmp_loss*mask) / torch.sum(mask)  # los: 标量

        return los  # 返回单类别的平均损失（标量）


def load_model(conf):
    device = conf.device
    model = Casrel(conf)
    model.to(device)
    # 因为本次模型借助BERT做fine_tuning， 因此需要对模型中的大部分参数进行L2正则处理防止过拟合，包括权重w和偏置b
    # prepare optimzier
    # named_parameters()获取模型中的参数和参数名字
    # print(f'model_-->{model.parameters()}')
    # print(f'model_type-->{type(model.parameters())}')
    param_optimizer = list(model.named_parameters())
    # print(f'param_optimizer--->{param_optimizer}')
    # no_decay中存放不进行权重衰减的参数{因为bert官方代码对这三项免于正则化}
    no_decay = ["bias", "LayerNorm.bias", "LayerNorm.weight"]
    # any()函数用于判断给定的可迭代参数iterable是否全部为False，则返回False，如果有一个为True，则返回True
    # 判断param_optimizer中所有的参数。如果不在no_decay中，则进行权重衰减;如果在no_decay中，则不进行权重衰减
    optimizer_grouped_parameters = [
        {"params": [p for n, p in param_optimizer if not any(
            nd in n for nd in no_decay)], "weight_decay": 0.01},
        {"params": [p for n, p in param_optimizer if any(nd in n for nd in no_decay)], "weight_decay": 0.0}]

    optimizer = optim.AdamW(
        optimizer_grouped_parameters, lr=conf.learning_rate)
    # 是否需要对bert进行warm_up。这里默认不进行
    sheduler = None

    return model, optimizer, sheduler, device


if __name__ == '__main__':
    # model = Casrel(conf)
    # print(model)
    # train_dataloader, dev_dataloader, test_dataloader = get_data()
    # for inputs, labels in train_dataloader:
    #     results = model(**inputs)
    #     my_loss = model.compute_loss(**results, **labels)
    #     print(f'my_loss--》{my_loss}')
    #     # print(f'pred_sub_heads--》{results["pred_sub_heads"].shape}')
    #     # print(f'pred_sub_tails--》{results["pred_sub_tails"].shape}')
    #     # print(f'pred_obj_heads--》{results["pred_obj_heads"].shape}')
    #     # print(f'pred_obj_tails--》{results["pred_obj_tails"].shape}')
    #     break
    load_model(conf)

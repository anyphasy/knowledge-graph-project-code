import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from AI22_config import *
from itertools import chain
from collections import Counter

# 实例化config类
conf = Config()

# 定义初始化的字典
relation2id = {}

with open(conf.rel_data_path, 'r', encoding='utf-8') as fr:
    for line in fr.readlines():
        rel, idx = line.rstrip().split(' ')
        if rel not in relation2id:
            relation2id[rel] = idx

# print(f'relation2id--》{relation2id}')


def sent_padding(sentence:list, word2id:dict):
    """把句子 words 转为 id 形式，并自动补全为 max_len 长度。"""
    ids = []
    for word in sentence:
        if word not in word2id:
            ids.append(word2id["UNKNOW"])
        else:
            ids.append(word2id[word])
    # 句子长短截断或者补齐
    if len(ids) >= conf.max_len:
        return ids[:conf.max_len]
    ids.extend([word2id["BLANK"]]*(conf.max_len-len(ids)))

    return ids

def pos(num):
    """
    对pos位置信息进行编码, 范围[-70, 70] 映射到 [0, 140], 大于70的映射到142, 小于-70的映射到0
    """
    if num < -70:
        return 0
    if num >= -70 and num <= 70:
        return num+70
    if num > 70:
        #TODO:硬编码
        return 142

def position_padding(pos_ids):
    """把 pos位置信息 转为 id 形式，并自动补全为 max_len 长度。"""
    # print(f'pos_ids--》{pos_ids}')
    # 将id转换为正数
    ids = [pos(idx) for idx in pos_ids]
    # 对句子长短截断补齐
    if len(ids) >= conf.max_len:
        return ids[:conf.max_len]
    #TODO:硬编码

    ids.extend([142]*(conf.max_len - len(ids)))
    return ids

# 读取文件内容
def get_txt_data(data_path):
    # 定义初始的变量
    datas = []
    labels = []
    positionE1 = []
    positionE2 = []
    entities = []
    # 读取文件
    # count2id = {key: 0 for key, _ in relation2id.items()}
    # print(f'count2id--》{count2id}')
    with open(data_path, encoding='utf-8') as fr:
        for line in fr.readlines():
            # print(f'line--》{line}')
            str_list = line.strip().split(' ', maxsplit=3)
            assert len(str_list) == 4
            # print(f'str_list--》{str_list}')
            if str_list[2] not in relation2id:
                continue
            # if count2id[str_list[2]] > 2000:
            #     continue
            # else:
            entities.append([str_list[0], str_list[1]])
            sentence = []
            # 获取第一个实体的索引位置
            index1 = str_list[3].index(str_list[0])
            position1 = []
            index2 = str_list[3].index(str_list[1])
            position2 = []
            for idx, word in enumerate(str_list[3]):
                sentence.append(word)
                # 计算每个token相对于实体的位置
                position1.append(idx-index1)
                position2.append(idx-index2)
            datas.append(sentence)
            positionE1.append(position1)
            positionE2.append(position2)
            labels.append(relation2id[str_list[2]])
            # count2id[str_list[2]] += 1

    return datas, labels, positionE1, positionE2, entities

def get_word2id(datapath):
    """
    datapath=train_data_path
    获取数据集中所有的token，并转换为id形式
    """
    datas, labels, positionE1, positionE2, entities = get_txt_data(datapath)
    # 获取样本中的所有的token
    words_list = list(set(chain(*datas)))
    # print(f'words_list--》{words_list[:10]}')
    words_list.sort()
    # print(f'words_list.sort--》{words_list[:10]}')
    # 打印加入之前的长度
    # len_words_list = len(words_list)
    # print(f'len_words_list--》{len_words_list}')
    # 追加test文件的词,加入之后要去重
    datas, labels, positionE1, positionE2, entities = get_txt_data(conf.test_data_path)
    words_list.extend(list(set(chain(*datas))))
    # print(f'words_list.sort--》{words_list[:10]}')
    # 去重
    words_list = list(set(words_list))
    # 打印加入之后的长度
    # len_words_list = len(words_list)
    # print(f'加入之后len_words_list--》{len_words_list}')
    # print(f'words_list.sort--》{words_list[:10]}')
    # 得到word2id以及id2word
    word2id = {word: idx for idx, word in enumerate(words_list)}
    id2word = {idx: word for idx, word in enumerate(words_list)}
    word2id["BLANK"] = len(word2id)
    word2id["UNKNOW"] = len(word2id)
    id2word[len(id2word)] = 'BLANK'
    id2word[len(id2word)] = 'UNKNOW'
    return word2id, id2word




if __name__ == '__main__':

    word2id, id2word = get_word2id(datapath=conf.train_data_path)
    print(f'word2id--》{word2id}')
    print(f'id2word--》{id2word}')

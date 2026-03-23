
import sys
import os

# 获取当前文件所在目录（model文件夹）
current_file_path = os.path.abspath(__file__)
current_dir = os.path.dirname(current_file_path)
# 获取上级目录（LSTM_CRF文件夹）
parent_dir = os.path.dirname(current_dir)
# print(f'{os.path.basename(__file__)}上上级目录路径:{parent_dir}')
# 把utils文件夹加入搜索路径
# sys.path.append(os.path.join(parent_dir, "utils"))
sys.path.append(parent_dir)
from AI22_config import *
conf = Config()
def build_data():
    datas = list() #[]
    sample_x = []
    sample_y = []
    vocab_list = ["PAD", "UNK"]
    with open(conf.train_path, 'r', encoding='utf-8')as fr:
        for line in fr.readlines():
            word_tag = line.rstrip().split('\t')
            # print(f'word_tag--》{word_tag}')
            if not word_tag:
                continue
            word = word_tag[0]
            if not word :
                continue
            tag = word_tag[1]
            sample_x.append(word)
            sample_y.append(tag)
            if word not in vocab_list:
                vocab_list.append(word)
            if word in ['。', '?', '!', '！', '？']:
                datas.append([sample_x, sample_y])
                sample_x = []
                sample_y = []
    word2id = {word: idx for idx, word in enumerate(vocab_list)}
    write_vocab(vocab_list, conf.vocab_path)
    return datas, word2id


def write_vocab(words_list, file_path):
    with open(file_path, 'w', encoding='utf-8')as fw:
        fw.write('\n'.join(words_list))

if __name__ == '__main__':
    datas, word2id = build_data()
    print(f'datas的长度--》{len(datas)}')
    print(f'datas[:2]--》{datas[:2]}')
    print(f'word2id--》{word2id}')

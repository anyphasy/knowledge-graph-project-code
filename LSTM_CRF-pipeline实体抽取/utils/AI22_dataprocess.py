import json
import os
# from rich import print
# from pprint import pprint
from collections import Counter
# os.chdir('..')
# cur = os.getcwd()
current_dir = os.path.dirname(os.path.abspath(__file__))
# 再上一级录
parent_dir = os.path.dirname(current_dir)
print('当前数据处理默认工作目录：', parent_dir)

print(os.path.join(parent_dir, 'data/labels.json'))


class TransferData():
    def __init__(self):
        self.label_dict = json.load(open(os.path.join(parent_dir, 'data/labels.json')))
        self.seq_tag_dict = json.load(open(os.path.join(parent_dir, 'data/tag2id.json')))
        self.origin_path = os.path.join(parent_dir, 'data_origin')
        self.train_filepath = os.path.join(parent_dir, 'data/train.txt')

    def transfer(self):
        with open(self.train_filepath, 'w', encoding='utf-8') as fr:
            for root, dirs, files in os.walk(self.origin_path):
                # print(f'root--》{root}')
                # print(f'dirs--》{dirs}')
                # print(f'files--》{files}')
                # print('*'*80)
                for file in files:
                    # 获得某一个文件的绝对路径
                    file_path = os.path.join(root, file)
                    if 'original' not in file_path:
                        continue
                    # print(f'file_path--》{file_path}')
                    label_filepath = file_path.replace('.txtoriginal', '')
                    # print(f'label_filepath-->{label_filepath}')
                    res_dict = self.read_label_txt(label_filepath)
                    # print(f'res_dict--》{res_dict}')
                    with open(file_path, encoding='utf-8')as f:
                        content = f.read().strip()
                        for idx, word in enumerate(content):
                            word_tag = res_dict.get(idx, 'O')
                            fr.write(word + '\t' + word_tag + '\n')

    def read_label_txt(self, label_filepath):
        res_dict = {}
        with open(label_filepath, encoding='utf-8')as fr:
            for line in fr.readlines():
                res = line.strip().split('\t')
                # print(f'res--》{res}')
                start = int(res[1])
                end = int(res[2])
                label = res[3]
                label_tag = self.label_dict.get(label)
                for i in range(start, end+1):
                    if i == start:
                        tag = 'B-' + label_tag
                    else:
                        tag = 'I-' + label_tag
                    res_dict[i] = tag

        return res_dict







if __name__ == '__main__':
    ...
    # td = TransferData()
    # td.transfer()

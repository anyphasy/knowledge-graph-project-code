import pandas as pd
import numpy as np
import os
from collections import Counter
import jieba
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
# 获取当前py文件工作的路径
base_path = os.getcwd()
print(base_path)

# 读取文件
entity_data = pd.read_csv(os.path.join(base_path, 'data/entity_disambiguation/entity_list.csv'))
print(f'entity_data--》{entity_data.head()}')
print(f'entity_data--》{entity_data["entity_name"].values.tolist()}')

valid_data = pd.read_csv(os.path.join(base_path, 'data/entity_disambiguation/valid_data.csv'),  encoding='gb18030')
print(f'valid_data--》{valid_data.head()}')
# 将实体名称拼接成一个长字符串，并用'|'分隔，用于统计实体名称的出现次数
s = ''
keyword_list = []
for i in entity_data["entity_name"].values.tolist():
    s += i + '|'
print(f's--》{s}')

# 统计实体名称在字符串中的出现次数，如果某个名称出现次数超过一次，则将其加入keyword_list（关键词列表）

for key, value in Counter(s.split('|')).items():
    if value > 1:
        keyword_list.append(key)
print(f'keyword_list--》{keyword_list}')



# 将实体描述和验证句子合并用于TF-IDF训练
all_sentences = []
# 添加实体描述
for i in entity_data["desc"].values:
    all_sentences.append(' '.join(jieba.lcut(i)))
# 添加验证数据中的句子
for i in valid_data["sentence"].values:
    all_sentences.append(' '.join(jieba.lcut(i)))

print(f'all_sentences--》{len(all_sentences)}')
# 实例化tfidf对象

vectorizer = TfidfVectorizer()
# 得到tf-idf矩阵
X = vectorizer.fit_transform(all_sentences)
print(X)
print(X.toarray().shape)
# print(X.toarray())
# print(vectorizer.get_feature_names_out())
# print(len(vectorizer.get_feature_names_out()))

def get_entityid(neighbor_sentence):
    # 定义获取实体ID的函数，根据给定的句子计算其与实体描述的TF-IDF余弦相似度，返回最相似的实体ID
    idx = 1001
    new_list = [' '.join(jieba.lcut(neighbor_sentence))]
    # print(f'new_list--》{new_list}')
    # print(vectorizer.transform(new_list))
    # print(vectorizer.transform(new_list).toarray().shape)
    # print(cosine_similarity(vectorizer.transform(new_list), X))  # 计算句子与所有实体描述的余弦相似度
    res = cosine_similarity(vectorizer.transform(new_list), X)[0]
    top_idx = np.argsort(res[:16])[-1]  # 获取最相似的实体在TF-IDF矩阵中的索引
    # print(np.argsort(res))
    return idx+top_idx

''''
如果关键词的位置i大于10，并且i加上关键词长度k_len之后的位置小于句子总长度减9，
那么neighbor_sentence就是关键词前后各取10个字符的范围。
如果i小于10，那么只取前20个字符；如果i+k_len接近句尾，就取最后20个字符。
'''
# 初始化一些变量
row = 0 #初始化行号
result_data = []
neighbor_sentence = ''


# 遍历每个需要实体消歧的句子
for context in valid_data["sentence"]:
    # print(f'当前处理的句子context--》{context}')
    res = [row]  # 初始化结果列表，首先添加当前行号
    for keyword in keyword_list:
        if keyword in context:
            # print(f'keyword--》{keyword}')
            # 计算关键词（实体）的长度
            keyword_len = len(keyword)
            # print(f'keyword_len--》{keyword_len}')
            ss = ''
            for i in range(len(context)):
                if context[i: i+keyword_len] == keyword:
                    s = str(i) + '-' + str(i+keyword_len) + ":"
                    # print(f's--》{s}')
                    if i > 10 and i+keyword_len < len(context)-9:
                        neighbor_sentence = context[i-10: i+keyword_len+10]
                    elif i <= 10:
                        neighbor_sentence = context[:20]
                    elif i+keyword_len > len(context)-9:
                        neighbor_sentence = context[-20:]
                    # print(f'neighbor_sentence--》{neighbor_sentence}')

                    # 调用get_entityid函数，获取与邻近句子最相似的实体ID
                    s += str(get_entityid(neighbor_sentence))
                    # print(f's----》{s}')
                    # print('*' * 80)
                    ss += s + '|'

            res.append(ss[:-1])
    result_data.append(res)
    row += 1

print(f'result_data--》{result_data}')
# 将上面的result_data的结果保存到csv格式的文件中去

print()

df1 = pd.DataFrame(result_data, columns=["id", "ned"])
df1.to_csv('entity_disambiguation_submit.csv',index=False)
# -*- coding:utf-8 -*-
import os
import pickle
import random
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics import f1_score
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

seed = 222
random.seed(seed)
np.random.seed(seed)


def load_data(data_path):
    X, y = [], []
    with open(data_path, 'r', encoding='utf-8')as fr:
        for line in fr.readlines():
            sequence, label = line.strip().split(',')
            # print(f'sequence--》{sequence}')
            # print(f'label--》{label}')
            # 对句子进行字符切分，并且用空格连接
            words_str = ' '.join(list(sequence))
            # print(f'words_str--》{words_str}')
            X.append(words_str)
            y.append(label)
    seq_index = np.arange(len(X))
    np.random.shuffle(seq_index)
    # 打乱顺序后重新生成样本
    X = [X[idx] for idx in seq_index]
    y = [y[idx] for idx in seq_index]
    return X, y

def run(data_path, model_save_path):
    # 读取数据
    X, y = load_data(data_path)
    # 对y标签进行去重复，并重新排序
    label_set = sorted(list(set(y)))
    # print(f'label_set--》{label_set}')
    # 制定label2id的字典
    label2id = {label: idx for idx, label in enumerate(label_set)}
    # print(f'label2id--》{label2id}')
    # 制定id2label的字典
    id2label = {value: key for key, value in label2id.items()}
    # print(f'id2label--》{id2label}')
    # 将原始的数据集中的每个样本的标签转换为id
    y = [label2id[i] for i in y]
    # print(f'转换为id的y--》{y}')
    # print(f'label2id-->{label2id.items()}')
    label_names = sorted(label2id.items(), key=lambda kv:kv[1], reverse=False)

    target_names = [i[0] for i in label_names]
    print(f'target_names-->{target_names}')
    labels = [i[1] for i in label_names]
    print(f'labels-->{labels}')
    # 切分数据集
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.15, random_state=42)
    # print(f'X_train--》{len(X_train)}')
    # print(f'X_test--》{len(X_test)}')
    # print(f'y_train--》{len(y_train)}')
    # print(f'y_test--》{len(y_test)}')
    # min_df=0.0：表示词汇表中最小文档频率阈值。设为 0.0 表示不排除任何词，即使它只在一个文档中出现过。
    # max_df：表示词汇表中最大文档频率阈值。设为 0.9 表示排除在超过 90% 文档中出现的词。
    vec = TfidfVectorizer(ngram_range=(1, 3), min_df=0.0, max_df=0.9, analyzer='char')
    train_x = vec.fit_transform(X_train)
    test_x = vec.transform(X_test)
    # print(f'train_x-->{train_x}')
    # print(f'test_x-->{test_x}')
    # -------------LR--------------
    # C=8：该参数是正则化强度的倒数。较小的值表示更强的正则化。值为 8 表示适度的正则化，有助于防止过拟合，通过惩罚较大的系数来实现
    #n_jobs=4：指定用于并行处理的CPU核数
    # max_iter=400：模型训练的最大迭代次数
    # multi_class='ovr'：指定多分类问题的处理方式。ovr（one-vs-rest）表示对每个类分别训练一个二分类器，
    # multi_class='multinomial'，直接优化多分类的交叉熵损失函数，使用Softmax函数输出概率分布。
    # 实例化逻辑回归模型
    LR = LogisticRegression(C=8, n_jobs=4, max_iter=400, multi_class='ovr')
    LR.fit(train_x, y_train)
    preds = LR.predict(test_x)
    print(f'preds--》{preds}')
    print(classification_report(y_test, preds, target_names=target_names))
    print(confusion_matrix(y_test, preds, labels=labels))
    # -------------GBDT--------------
    # 450代表450棵树；max_depth代表树深度
    # -------------gbdt--------------

    gbdt = GradientBoostingClassifier(n_estimators=450, learning_rate=0.01,max_depth=8, random_state=24)
    gbdt.fit(train_x, y_train)
    pred = gbdt.predict(test_x)
    print(classification_report(y_test, pred, target_names=target_names))
    print(confusion_matrix(y_test, pred, labels=labels))
    # 融合两个模型的结果
    print('*' * 80)
    lr_pred = LR.predict_proba(test_x)
    print(f'lr_pred--》{lr_pred}')
    gbdt_pred = gbdt.predict_proba(test_x)
    print(f'gbdt_pred--》{gbdt_pred}')
    pred = np.argmax((lr_pred+gbdt_pred)/2, axis=1)
    print(f'pred--》{pred}')
    print(classification_report(y_test, pred, target_names=target_names))
    print(confusion_matrix(y_test, pred, labels=labels))
    # 保存变量
    pickle.dump(id2label, open(os.path.join(model_save_path, 'id2label.pkl'), 'wb'))
    pickle.dump(vec, open(os.path.join(model_save_path, 'vec.pkl'), 'wb'))
    pickle.dump(LR, open(os.path.join(model_save_path, 'LR.pkl'), 'wb'))
    pickle.dump(gbdt, open(os.path.join(model_save_path, 'gbdt.pkl'), 'wb'))
if __name__ == '__main__':
   run(data_path='data/train.txt',model_save_path='save_model')
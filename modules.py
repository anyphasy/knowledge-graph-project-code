# -*- coding:utf-8 -*-
import os
import re
import json
import requests
import random
from py2neo import Graph
from NLU.Chatty_intention.clf_model import CLFModel
from kg_config import *
from joint_utils.kg_utils import *
# graph = Graph("http://localhost:7474", auth=("neo4j", "12345")) #旧版

graph = Graph("neo4j://localhost:7687", auth=("neo4j", "12345678"))
clf_model = CLFModel('./NLU/Chatty_intention/save_model/')

# 定义第一个函数


def classifier(text):
    """
    判断是否是闲聊意图，以及是什么类型闲聊
    """
    return clf_model.predict(text)

# 定义第二个函数：医疗意图识别
def intent_classifier(text):
    url = 'http://127.0.0.1:6001/service/api/bert_intent_recognize'
    data = {"text": text}
    headers = {'Content-Type': 'application/json; charset=utf8'}
    reponse = requests.post(url, data=json.dumps(data), headers=headers)
    if reponse.status_code == 200:
        reponse = json.loads(reponse.text)
        return reponse['result']
    else:
        return -1

# 定义第三个函数：槽位识别
def slot_recognizer(sample):
    url = 'http://127.0.0.1:6002/service/api/medical_ner'
    data = {"text": sample}
    headers = {'Content-Type': 'application/json;charset=utf8'}
    reponse = requests.post(url, data=json.dumps(data), headers=headers)
    if reponse.status_code == 200:
        reponse = json.loads(reponse.text)
        # print(f'reponse--》{reponse}')
        return reponse['result']
    else:
        return -1

# 定义第四个函数：获取自定义闲聊回复话术
def gossip_robot(intent):
    return random.choice(gossip_corpus[intent])


# 定义第四个函数：获取医疗信息的答案
def medical_robot(text):
    """
    如果确定是诊断意图则使用该方法进行诊断问答
    """
    print(f'当前接受的用户的输入是：{text}')
    semantic_slot = semantic_parser(text)
    print('&'*80)
    print(f'semantic_slot——————》解析后的结果--》{semantic_slot}')
    answer = get_answer(semantic_slot)
    return answer

# 定义第六个函数：解析文本语意，填槽
def semantic_parser(text):
    # 作用：对文本解析，填槽，并根据意图强度来确认回复策略
    # 第一步：进行医疗的意图识别
    print('*'*80)
    intent_result = intent_classifier(text)
    print(f'intent_result-->{intent_result}')
    # 第二步：进行槽位识别（NER）
    slot_ner = slot_recognizer(text)
    print(f'slot_ner--》{slot_ner}')
    # 判断
    if intent_result == -1 or slot_ner == -1 or intent_result['name'] == "其它" or len(slot_ner) == 0:
        return semantic_slot.get("unrecognized")
    # 根据医疗意图识别的结果，去获得对应的槽位信息
    slot_info = semantic_slot.get(intent_result.get("name"))
    print(f'slot_info--》{slot_info}')
    # 填槽
    slots = slot_info.get("slot_list")
    print(f'slots-——>{slots}')
    solt_values = {}
    for key, value in slot_ner.items():
        if value.lower() == slots[0].lower():
            solt_values[slots[0]] = key

    print(f'solt_values--》{solt_values}')
    slot_info['slot_values'] = solt_values

    print(f'new--slot_info--》{slot_info}')
    # 根据意图强度来确认回复策略
    threshold = intent_result.get("confidence")

    if threshold >= intent_threshold_config["accept"]:
        slot_info["intent_strategy"] = "accept"
    elif threshold >= intent_threshold_config["deny"]:
        slot_info["intent_strategy"] = "clarify"
    else:
        slot_info["intent_strategy"] = "deny"

    return slot_info


# 定义第七个函数：得到知识图谱的答案
def get_answer(slot_info):
    """
    根据语义槽获取答案回复
    """
    print('%'*80)
    cql_template = slot_info.get("cql_template")
    print(f'cql_template--》{cql_template}')
    reply_template = slot_info.get("reply_template")
    ask_template = slot_info.get("ask_template")
    slot_values = slot_info.get("slot_values")
    strategy = slot_info.get("intent_strategy")
    print(f'11slot_info-->{slot_info}')

    if not slot_values:
        return slot_info

    if strategy == 'accept':
        cql = []
        if isinstance(cql_template, list):
            for cyphl in cql_template:
                cql.append(cyphl.format(**slot_values))
        else:
            cql = cql_template.format(**slot_values)
        print(f'cypher语句--》{cql}')
        answer = neo4j_searcher(cql)
        print(f'11answer--》{answer}')
        if not answer:
            slot_info["replay_answer"] = "唔~我装满知识的大脑此刻很贫瘠"
        else:
            pattern = reply_template.format(**slot_values)
            slot_info["replay_answer"] = pattern + answer
    elif strategy == 'clarify':
        print(f'进入clarify')
        # 澄清用户是否问该问题
        pattern = ask_template.format(**slot_values)
        slot_info["replay_answer"] = pattern
        # 得到肯定意图之后需要给用户回复的答案
        cql = []
        if isinstance(cql_template,list):
            for cqlt in cql_template:
                cql.append(cqlt.format(**slot_values))
        else:
            cql = cql_template.format(**slot_values)
        print(f'cql--》{cql}')
        answer = neo4j_searcher(cql)
        print(f'answer-->{answer}')
        if not answer:
            slot_info["replay_answer"] = "唔~我装满知识的大脑此刻很贫瘠"
        else:
            pattern = reply_template.format(**slot_values)
            slot_info["choice_answer"] = pattern + answer
    elif strategy == "deny":
        slot_info["replay_answer"] = slot_info.get("deny_response")

    return slot_info

# 定义第八个函数：基于cypher语句去查询Neo4j的结果
def neo4j_searcher(cql):
    print('#'*80)
    print(f'找到cql--》{cql}')
    # cql-->类型：有可能是列表（存储了多个cypher语句），也有可能是个字符串，就是一个cypher语句
    # ...
    result = ''
    if isinstance(cql, list):
        for sub_sql in cql:
            # print(f'sub_sql--》{sub_sql}')
            data = graph.run(sub_sql).data()
            print(f'data--》{data}')
            if not data:
                continue
            rst = []
            for d in data:
                d = list(d.values())
                if isinstance(d[0], list):
                    rst.extend(d[0])
                else:
                    rst.extend(d)
            data = "、".join([str(i) for i in rst])
            result += data+"\n"
            print(f'result--》{result}')

    else:
        data = graph.run(cql).data()
        print(f'执行完cypher语句后的结果--》{data}')
        if not data:
            return result
        rst = []
        for d in data:
            d = list(d.values())
            if isinstance(d[0], list):
                rst.extend(d[0])
            else:
                rst.extend(d)
                # print(f'rst--》{rst}')
        data = '、'.join([str(i) for i in rst])
        # print(f'data--->{data}')
        result += data
    return result




if __name__ == '__main__':
    answer = medical_robot("慢性支气管炎怎么治疗")
    print(answer)


    # text = '你错了'
    # result = classifier(text)
    # print(result)
    # print(gossip_robot(result))
    # text = "不同类型的肌无力症状表现有什么不同？"
    # result = intent_classifier(text)
    # print(result)
    # text = "我朋友的父亲除了患有糖尿病，无手术外伤史及药物过敏史"
    # result = slot_recognizer(text)
    # print(result)
    # '''
    # 测试用例：
    # 支气管炎可以吃什么，不可以吃什么食物
    # 支气管炎一般有什么症状
    # '''
    # print("你好，我是你的AI医生\n")
    # while True:
    #     user_input = input()
    #     # 第一次意图识别
    #     user_intent = classifier(user_input)
    #     print(f'user_intent-->{user_intent}')
    #     if user_intent in ["greet", "goodbye", "deny", "isbot"]:
    #         print(f'这是闲聊')
    #         reply = gossip_robot(user_intent)
    #         print(f'闲聊的reply--》{reply}')
    #     elif user_intent == "accept":
    #         print(f'这是accept')
    #         reply = load_user_dialogue_context()
    #         reply = reply.get("choice_answer")
    #         print(f'回复111--》{reply}')
    #     else:
    #         print(f'这是medical_robot')
    #         reply = medical_robot(user_input)
    #         print('@'*80)
    #         print(f'medical_robot-->reply--》{reply}')
    #         if reply["slot_values"]:
    #             dump_user_dialogue_context(reply)
    #         reply = reply.get("replay_answer")
    #         print(f'回复--》{reply}')
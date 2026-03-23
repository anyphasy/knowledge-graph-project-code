import json
from py2neo import Graph
from tqdm import tqdm
# graph = Graph("http://localhost:7474", auth=("neo4j", "12345"))
# print(graph)

def print_medical_inf(data_path):
    i = 0
    with open(data_path, 'r', encoding='utf-8')as fr:
        lines = fr.readlines()
        print(f'lines的长度--》{len(lines)}')
        for line in lines:
            data = json.loads(line)
            # print(f'data--->{data}')
            # print(f'data--->{type(data)}')
            print(json.dumps(data, indent=4, sort_keys=True, separators=(', ', ': '), ensure_ascii=False))
            i += 1
            print('*'*80)
            if i == 5:
                break

class MedicalExtractor(object):
    def __init__(self):
        super().__init__()
        # self.graph = Graph("http://localhost:7474", auth=("neo4j", "12345"))
        # 新版
        self.graph=Graph("neo4j://localhost:7687", auth=("neo4j", "12345678"))
        # 共4类节点
        self.drugs = [] # 药品
        self.foods = [] #　食物
        self.diseases = [] #疾病
        self.symptoms = []#症状

        # 构建节点实体关系
        self.rels_noteat = [] # 疾病－忌吃食物关系
        self.rels_doeat = [] # 疾病－宜吃食物关系
        self.rels_recommanddrug = [] # 疾病－热门药品关系
        self.rels_symptom = []  # 疾病症状关系


    def extract_triples(self, data_path):
        print(f'开始进行spo三元组的抽取')
        # 读取文件数据
        with open(data_path, 'r', encoding='utf-8') as fr:
            lines = fr.readlines()
            for line in tqdm(lines):
                data = json.loads(line)
                # print(f'data-->{data}')
                # 根据name获得疾病
                disease = data["name"]
                self.diseases.append(disease)
                # 处理症状
                if 'symptom' in data:
                    # 存储症状的实体
                    self.symptoms += data["symptom"]
                    # 存储疾病和症状的关系
                    for symptom in data["symptom"]:
                        self.rels_symptom.append([disease, 'has_symptom', symptom])
                # print(f'self.rels_symptom-——》{self.rels_symptom}')
                # print(f'self.symptoms-——》{self.symptoms}')

                # 并发症
                if "acompany" in data:
                    for acompany in data["acompany"]:
                        self.diseases.append(acompany)
                # print(f' self.diseases-->{ self.diseases}')

                # 药品
                if 'recommand_drug' in data:
                    self.drugs += data["recommand_drug"]
                    for drug in data["recommand_drug"]:
                        self.rels_recommanddrug.append([disease, 'recommand_drug', drug])

                # 食物
                if 'not_eat' in data:
                    self.foods += data["not_eat"]
                    for _not in data["not_eat"]:
                        self.rels_noteat.append([disease, 'not_eat', _not])

                # 食物
                if 'do_eat' in data:
                    self.foods += data["do_eat"]
                    for _do in data["do_eat"]:
                        self.rels_doeat.append([disease, 'do_eat', _do])

                # 药物详情
                if 'drug_detail' in data:
                    for drug_d in data["drug_detail"]:
                        word_list = drug_d.split('(')
                        if len(word_list) == 2:
                            p, d = word_list
                            drug = d.rstrip(')')
                            self.drugs.append(drug)
                        else:
                            drug = word_list[0]
                            self.drugs.append(drug)


    def write_nodes(self, entities, entity_type):
        print("写入{}实体".format(entity_type))
        for node in tqdm(set(entities)):
            sql = '''MERGE (n:{label_name}{{name:"{node_name}"}})'''.\
                format(label_name=entity_type,node_name=node.replace("'",""))
            try:
                self.graph.run(sql)
            except Exception as e:
                print(e)
                print(sql)

    def create_entities(self):
        self.write_nodes(self.drugs, '药品')
        self.write_nodes(self.symptoms, '症状')
        self.write_nodes(self.foods, '食物')
        self.write_nodes(self.diseases, '疾病')

    def write_relations(self, triples, head_type, tail_type):
        # print(f'triples--》{triples[:2]}')
        # print(f'head_type--》{head_type}')
        # print(f'tail_type--》{tail_type}')
        # 打印导入的是什么关系
        print("导入'{}'关系类型的数据".format(triples[0][1]))
        # 书写创建关系的cypher语句
        for sub, relation, obj in tqdm(triples):
            sql = """MATCH (p:{head_type}),(q:{tail_type}) 
                     WHERE p.name='{sub_name}' AND q.name='{obj_name}'
                     MERGE (p) - [r:{relation}]-> (q)"""\
                .format(head_type=head_type, tail_type=tail_type, sub_name=sub, obj_name=obj, relation=relation)
            try:
                self.graph.run(sql)
            except Exception as e:
                print(e)
                print(sql)


    def create_spo(self):
        self.write_relations(self.rels_noteat, "疾病", '食物')
        self.write_relations(self.rels_doeat, "疾病", '食物')
        self.write_relations(self.rels_recommanddrug, "疾病", '药品')
        self.write_relations(self.rels_symptom, "疾病", '症状')
if __name__ == '__main__':
    kg = MedicalExtractor()
    # 全删
    # kg.graph.delete_all()
    # kg.extract_triples(data_path='medical.json')
    # kg.create_entities()
    # print(kg.drugs[:2])
    # print(kg.symptoms[:2])
    # print(kg.foods[:2])
    # print(kg.diseases[:2])
    # print(kg.rels_symptom[:2])
    # kg.create_spo()
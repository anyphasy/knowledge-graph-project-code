项目讲义链接见https://jx7281bgmy0.feishu.cn/wiki/M43LwzMGeinAD5kUunYc18eqnVd

7.4 医疗KBQA系统实现

这个章节项目包括NLU,logs,joint_utils文件夹和kg_config.py main.py modules.py文件⬇️

<img src="assets/image-20260323180903188.png" alt="image-20260323180903188" style="zoom: 67%;" />

知识图谱创建(参见6.2 医疗知识图谱的搭建)需要先在Build_KG-医疗知识图谱的搭建\main.py执行kg.create_entities()创建实体导入neo4j数据库

,再执行create_spo()导入关系,耗时很长,导入之后才能进行"7.4 医疗KBQA系统实现"

<img src="assets/image-20260323181018169.png" alt="image-20260323181018169" style="zoom:67%;" />

某些config文件需要配置bert-base-chinese的路径,

![image-20260323182057607](assets/image-20260323182057607.png)请自行配置,到https://hf-mirror.com/google-bert/bert-base-chinese/tree/main下载

![image-20260323182001397](assets/image-20260323182001397.png)

我下载后的结构

![image-20260323182025194](assets/image-20260323182025194.png)

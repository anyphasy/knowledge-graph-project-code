# 导入所需库
import ahocorasick
import jieba
import jieba.posseg as pseg
import time

# 定义测试文本和关键词列表
text = "苹果公司发布了新iPhone，而苹果是一种富含维生素的水果。实验结果显示结果正确。"
target_words = ["苹果", "结果"]


# 定义AC自动机匹配函数
def ac_match(text, target_words):
    # 初始化AC自动机对象
    automaton = ahocorasick.Automaton()

    # 将目标词添加到自动机中，并为每个词关联元组数据（索引，词本身）
    for idx, word in enumerate(target_words):
        automaton.add_word(word, (idx, word))

    # 构建自动机的失败指针（核心预处理步骤）
    automaton.make_automaton()

    # 存储匹配结果的列表
    matches = []

    # 遍历文本进行匹配（返回：结束位置, 关联值）
    for end_pos, (idx, word) in automaton.iter(text):
        # 计算起始位置 = 结束位置 - 词长 + 1
        start_pos = end_pos - len(word) + 1
        matches.append((word, start_pos, end_pos))
    return matches


# 执行AC自动机匹配并打印结果
ac_results = ac_match(text, target_words)
print("AC自动机匹配结果:", ac_results)


# 定义jieba分词匹配函数
def jieba_match(text, target_words):
    # 对文本进行词性标注分词（返回生成器）
    words = pseg.cut(text)

    matches = []
    # 遍历分词结果（词内容，词性标签）
    for word, flag in words:
        if word in target_words:
            # 根据词性标签简单判断词义
            meaning = "公司" if flag == 'nt' else (
                "水果" if flag == 'n' else
                "未知")
            matches.append((word, meaning))
    return matches


# 执行jieba分词匹配并打印结果
jieba_results = jieba_match(text, target_words)
print("jieba分词匹配结果:", jieba_results)

# ---------- 性能对比测试部分 ----------
# 生成测试数据：包含5万个"苹果"和5万个"结果"的文本
long_text = "苹果 " * 50000 + "结果 " * 50000
# 构建包含10002个关键词的列表（前两个真实词，后10000个虚拟词）
large_target_words = ["苹果", "结果"] + ["虚拟词{}".format(i) for i in range(10000)]

# 测试AC自动机性能
start = time.time()
ac_matches = ac_match(long_text, large_target_words)
ac_time = time.time() - start
# 测试jieba分词性能
start = time.time()
jieba_matches = jieba_match(long_text, large_target_words)
jieba_time = time.time() - start

# 打印性能对比结果
print(f"AC自动机耗时: {ac_time:.4f}s")
print(f"jieba分词耗时: {jieba_time:.4f}s")


# ---------- 歧义解决扩展部分 ----------
def resolve_ambiguity(text, matches):
    """基于上下文解决关键词歧义"""
    resolved = []
    for word, start, end in matches:
        # 提取关键词前后各5个字符的上下文（防止越界）
        context = text[max(0, start - 5):end + 5]

        # 根据关键词类型和上下文判断语义
        if word == "苹果":
            meaning = "公司" if "发布" in context else "水果"
        elif word == "结果":
            meaning = "结论" if "实验" in context else "果实"
        else:
            meaning = "未知"

        resolved.append((word, meaning, start, end))
    return resolved


# 结合AC自动机与上下文分析
ac_results = ac_match(text, target_words)  # 先进行快速匹配
final_results = resolve_ambiguity(text, ac_results)  # 后处理解决歧义
print("歧义解析结果:", final_results)
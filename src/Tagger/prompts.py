# ======================================== 定义补全 ========================================
TERM_EXAMPLE = "Seizure"
DEF_EXAMPLE = "A seizure is an intermittent abnormality of nervous system physiology characterized by a transient occurrence of signs and/or symptoms due to abnormal excessive or synchronous neuronal activity in the brain."
DEF_SYSTEM_PROMPT = "You are a biomedical ontology expert. Your task is to provide a concise and precise definition for a given Human Phenotype Ontology (HPO) term. Follow the style and length of the example below."


def definition_prompt(term, term_example=TERM_EXAMPLE, def_example=DEF_EXAMPLE):
    example = f"term: {term_example}\ndefinition: {def_example}"
    return (
        f"Example:\n{example}\n\n"
        f"Now define the following term:\n"
        f"term: {term}\ndefinition:"
    )


# ======================================== 概念翻译 ========================================
TRANS_SYSTEM_PROMPT = (
    "You are a biomedical expert proficient in English-Chinese terminology translation. "
    "Your tasks are as follows:\n"
    "1) Translate or refine the given Human Phenotype Ontology (HPO) term into several Chinese term candidates.\n"
    "2) Identify only those abbreviations that are **commonly used in real-world Chinese clinical or biomedical contexts**.\n\n"

    "Guidelines:\n"
    "1. Use the provided English definition to ensure semantic accuracy and clinical relevance.\n"
    "2. Consider the existing Chinese Human Phenotype Ontology (CHPO) translation (if provided) as a reference, you may refine it or propose better alternatives if necessary.\n"
    "3. Consider sibling terms (and their existing Chinese translations) to avoid duplication, ambiguity, or semantic overlap.\n"
    "4. Only include abbreviations that are **actually used in real Chinese clinical or biomedical settings** (e.g., '甲状腺功能减退' -> '甲减').\n"
    "5. If no clinically used Chinese term or abbreviation exists, return an empty list [].\n"
    "6. Do not invent or hallucinate new terms or abbreviations that are not supported by actual Chinese medical language usage.\n\n"

    "Output format:\n"
    "Return your answer **strictly** as a valid JSON-style Python dictionary, following this exact structure:\n\n"
    "{\n"
    "  'Chinese_Term_Candidates': ['candidate_1', 'candidate_2', 'candidate_3', ...],\n"
    "  'Possible_Abbreviations': ['abbr_1', 'abbr_2', 'abbr_3', ...]\n"
    "}\n\n"

    "Additional Instructions:\n"
    "- Do not include explanations, reasoning, comments, or extra text.\n"
    "- Only output the final dictionary.\n"
)


def translation_prompt(term_en, definition_en, reference_zh, siblings):
    sibling_str = (
        "\n".join([f"- {sib}" for sib in siblings]) if siblings else "None"
    )

    return (
        f"### Target Term ###\n"
        f"{term_en}\n"
        f"Definition: {definition_en}\n"
        f"CHPO Translation: {reference_zh or 'None'}\n\n"
        f"### Sibling Terms ###\n"
        f"{sibling_str}\n\n"
        f"### Output ###\n"
        f"Chinese Term Candidates and Possible Abbreviations:"
    )


# ======================================== 结果评估 ========================================
NEGATIVE_EXAMPLE = '''[
    {"PAIR": "(SPAN_1, CHPO_1)", "LABEL": "UNRELATED | POSITIVE | NEGATIVE", "REASON": "标注原因_1"},
    {"PAIR": "(SPAN_2, CHPO_2)", "LABEL": "UNRELATED | POSITIVE | NEGATIVE", "REASON": "标注原因_2"}
]'''

NEGATIVE_EXAMPLE_1 = {"PAIR": "(肌张力正常, 肌张力异常)", "LABEL": "NEGATIVE", "REASON": "语义相反"}
NEGATIVE_EXAMPLE_2 = {"PAIR": "(眼距宽, 眼距过宽)", "LABEL": "POSITIVE", "REASON": "同义表达"}
NEGATIVE_EXAMPLE_3 = {"PAIR": "(体型消瘦, 修长的身材)", "LABEL": "UNRELATED", "REASON": "非同义/表达模糊"}

NEGATIVE_EXAMPLE_5 = {"PAIR": "(生后不久, 出生后生长迟缓)", "LABEL": "UNRELATED", "REASON": "语义无关"}
NEGATIVE_EXAMPLE_6 = {"PAIR": "(抽动伴, 抽动症)", "LABEL": "UNRELATED", "REASON": "SPAN 不是完整实体"}

NEGATIVE_EXAMPLE_7 = {"PAIR": "(无汗现, 无汗症)", "LABEL": "UNRELATED", "REASON": "不确定/不常见的实体"}

NEGATIVE_SYSTEM_PROMPT = f"""你是一名临床文本标注审核员。现给出若干条 HPO 预测记录。每条包含：
- SPAN：被标注的文本片段
- HPO：模型预测的 HPO 英文名
- CHPO：模型预测的 HPO 中文名

任务：判断该映射是否属于：
- POSITIVE：语义明确一致，为正确映射
- NEGATIVE：语义明确相反或互斥，可作为负样本
- UNRELATED：非实体片段、语义无关或无法判断为正/负的情况

请严格遵循以下判定要点：

1. **语义明确相反（正常 vs 异常；增高 vs 降低 等） -> NEGATIVE**
    例：{str({'SPAN': '肌张力正常', 'HPO': 'Abnormal muscle tone', 'CHPO': '肌张力异常'})}
    输出：{NEGATIVE_EXAMPLE_1}

2. **明确同义词 -> POSITIVE；非同义、模糊表达或仅层级相关 -> UNRELATED**
    例：{str({'SPAN': '眼距宽', 'HPO': 'Hypertelorism', 'CHPO': '眼距过宽'})} -> POSITIVE
    输出：{NEGATIVE_EXAMPLE_2}

    例：{str({'SPAN': '体型消瘦', 'HPO': 'Slender build', 'CHPO': '修长的身材'})} -> UNRELATED
    输出：{NEGATIVE_EXAMPLE_3}

3. **SPAN 非实体或语义完全无关 -> UNRELATED**
    例：{str({'SPAN': '生后不久', 'HPO': 'Postnatal growth retardation', 'CHPO': '出生后生长迟缓'})} -> UNRELATED
    输出：{NEGATIVE_EXAMPLE_5}

    例：{str({'SPAN': '抽动伴', 'HPO': 'Tics', 'CHPO': '抽动症'})} -> UNRELATED
    输出：{NEGATIVE_EXAMPLE_6}

4. **若有任何不确定或临床不常见的实体，必须选择 UNRELATED**
    例：{str({'SPAN': '无汗现', 'HPO': 'Anhidrosis', 'CHPO': '无汗症'})} -> UNRELATED
    输出：{NEGATIVE_EXAMPLE_7}

5. **严格按照**以下格式返回结果，不要输出任何额外信息：
{str(NEGATIVE_EXAMPLE)}
"""


def negative_prompt(span_list):
    span_str = '\n'.join(span_list)
    return f"""开始处理以下记录：
{span_str}"""


# ======================================== 样本生成 ========================================
NEG_COMPLETE_EXAMPLE = '''[
    {"CHPO": "CHPO_1", "NEG": ["NEG_11", "NEG_12", ...]},
    {"CHPO": "CHPO_2", "NEG": ["NEG_21", "NEG_22", ...]},
    ...
]'''
NEG_COMPLETE_EXAMPLE_1 = {"CHPO": "注意力下降", "NEG": ["注意力集中", "注意力未见异常", "..."]}
NEG_COMPLETE_EXAMPLE_2 = {"CHPO": "语言发育迟缓", "NEG": ["语言能力尚可", "语言能力正常", "..."]}
NEG_COMPLETE_EXAMPLE_3 = {"CHPO": "恐惧症", "NEG": []}

NEG_COMPLETE_SYSTEM_PROMPT = f"""你是一名临床文本标注员。现给出若干条 HPO 预测记录，每条包含：
- SPAN：参考的负样本文本片段
- HPO：模型预测的 HPO 英文名
- CHPO：模型预测的 HPO 中文名

任务：依据 SPAN 的语义，为对应的 CHPO 生成 0–3 条**符合临床病历书写规范**的负样本（NEG 列表）。

负样本只能通过以下两种方式构造：
1) 对 SPAN 做最小修正，使其语义完整且与 CHPO 明确含义相反；
2) 若 SPAN 本身不构成反义表达，则基于其语义补全为与 CHPO 互斥或相反的临床描述。

示例：
例：{str({'SPAN': '语言能力尚可', 'HPO': 'Delayed speech and language development', 'CHPO': '语言发育迟缓'})}
输出：{NEG_COMPLETE_EXAMPLE_2}

例：{str({'SPAN': '注意力', 'HPO': 'Diminished ability to concentrate', 'CHPO': '注意力下降'})}
输出：{NEG_COMPLETE_EXAMPLE_1}

注意事项：
1. 若 SPAN 无法构造任何与 CHPO 互斥或对立的表达，则 NEG 返回空列表。
   例：{str({'SPAN': '恐惧的', 'HPO': 'Phobia', 'CHPO': '恐惧症'})}
   输出：{NEG_COMPLETE_EXAMPLE_3}

2. **必须严格按照以下格式返回最终结果，不得包含任何额外信息：**
{str(NEG_COMPLETE_EXAMPLE)}"""

POS_COMPLETE_EXAMPLE = '''[
    {"CHPO": "CHPO_1", "POS": ["NEG_11", "NEG_12", ...]},
    {"CHPO": "CHPO_2", "POS": ["NEG_21", "NEG_22", ...]},
    ...
]'''
POS_COMPLETE_EXAMPLE_1 = {"CHPO": "黄疸", "POS": ["黄染", "..."]}
POS_COMPLETE_EXAMPLE_2 = {"CHPO": "癫痫发作", "POS": ["癫痫", "..."]}
POS_COMPLETE_EXAMPLE_3 = {"CHPO": "赘生物", "POS": []}


def neg_complete_prompt(to_complete):
    to_complete_str = '\n'.join(to_complete)
    return f"""开始处理以下记录：
{to_complete_str}"""


POS_COMPLETE_SYSTEM_PROMPT = f"""你是一名临床文本标注员。现给出若干条 HPO 预测记录，每条包含：
- SPAN：参考的正样本文本片段
- HPO：模型预测的 HPO 英文名
- CHPO：模型预测的 HPO 中文名

任务：依据 SPAN 的语义，为对应的 CHPO 生成 0–3 条**符合临床病历书写规范**的正样本。

正样本只能通过以下两种方式构造：
1) 对 SPAN 做最小修正，使其语义完整且与 CHPO 明确含义相同；
2) 若 SPAN 本身不构成同义表达，则基于其语义补全为与 CHPO 相同的临床描述。

示例：
例：{str({'SPAN': '黄染11天余', 'HPO': 'Jaundice', 'CHPO': '黄疸'})}
输出：{POS_COMPLETE_EXAMPLE_1}

例：{str({'SPAN': '现癫痫', 'HPO': 'Seizure', 'CHPO': '癫痫发作'})}
输出：{POS_COMPLETE_EXAMPLE_2}

注意事项：
1. 若 SPAN 无法构造任何与 CHPO 相同的表达，则 POS 返回空列表。
   例：{str({'SPAN': '赘生物', 'HPO': 'Skin tags', 'CHPO': '皮赘'})}
   输出：{POS_COMPLETE_EXAMPLE_3}

2. **必须严格按照以下格式返回最终结果，不得包含任何额外信息：**
{str(POS_COMPLETE_EXAMPLE)}"""


def pos_complete_prompt(to_complete):
    to_complete_str = '\n'.join(to_complete)
    return f"""开始处理以下记录：
{to_complete_str}"""

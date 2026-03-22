import os

# HPO 参数
ROOT_NODES = ["HP:0000118"]

# LLM 参数
GPT_KEY = "<GPT KEY>"
GPT_BASE = "https://openrouter.ai/api/v1"

# 训练参数
MAXLEN = 64
POOLING = 'cls'  # ['cls', 'pooler', 'last-avg', 'first-last-avg']
BERT = 'bert-base-chinese'
MED_BERT = 'medbert-base-chinese'
MODEL_DIR = '../../ori_models/'
SAVE_DIR = '../../saved_models/'
BASE_DIR = '../../baselines/'
OUTPUT_DIR = '../../outputs/'

# 数据集参数
ORI_DATA_DIR = '../../ori_data/'
ORI_HPO_DIR = os.path.join(ORI_DATA_DIR, 'hpo_terms')
ORI_EHR_DIR = os.path.join(ORI_DATA_DIR, 'ehr_texts')
ORI_SUPP_DIR = os.path.join(ORI_DATA_DIR, 'enhance_terms')

DATA_DIR = '../../data/'
HPO_DIR = os.path.join(DATA_DIR, 'hpo_terms')
EHR_DIR = os.path.join(DATA_DIR, 'ehr_texts')
SUPP_DIR = os.path.join(DATA_DIR, 'enhance_terms')
TRAIN_DIR = os.path.join(DATA_DIR, 'training_data')

# 标注器参数
PREFIX_NEG = ["无", "未见", "未予", "未再", "未诉", "未及", "未闻", "未查", "未累及", "未显示", "未引出", "未出现",
              "未发现", "未触及", "未触到", "未波及", "未检出", "未检", "未测", "未发现异常", "未发现明显异常",
              "全无", "否认", "没有", "未有", "不伴有", "不伴随", "不伴", "不见", "不适于", "不适用", "不符合",
              "不明显", "不考虑", "不支持", "不提示", "不显示", "不证实", "排除", "排查", "免于", "如有",
              "否定", "拒绝", "从未", "尚未", "暂未", "未曾", "无明显", "无异常", "无特殊", "无明显异常",
              "无明显不适", "无不适", "无不良反应", "无异常表现", "无阳性体征"]
SUFFIX_NEG = ["正常", "阴性", "未见异常", "无异常", "无殊", "无明显异常", "良性", "稳定", "清晰", "未见明显异常",
              "未测出", "未见异常信号", "未见异常密度", "未见明显病变", "未见明确异常", "未检出", "未检测出", "N/A",
              "未提示异常", "未发现异常", "排除", "除外", "(-)", "（-）", "(－)", "（－）", "(一)", "（一）", "—", "－"]
EXCEPT_NEG = ["无诱因", "无明显诱因", "不除外", "不排除", "不能除外", "不能排除"]
RELATIVES = ["母亲", "母体", "父亲", "其父", "其母", "儿子", "女儿", "其子", "其女",
             "祖母", "祖父", "奶奶", "爷爷", "外祖母", "外祖父", "姥姥", "姥爷", "外公", "外婆",
             "丈夫", "妻子", "配偶", "叔", "伯", "舅", "姑", "姨", "兄", "哥", "弟", "姐", "妹"]

SPLIT_EN_REFINED = r'[,:;*\[\]{}!?…\\\"“”&\r\t\n.]'
SPLIT_EN_COARSE = r'[,;!…&\r\t\n.]'
SPLIT_CN_REFINED = r'[,:;*\[\]{}!?…\\\"“”&\r\t\n。，：；〔〕【】［］！？《》]'
SPLIT_CN_COARSE = r'[;!…&\r\t\n,，。；！]'
N_GRAM = 5

DELETE_KEYS = []

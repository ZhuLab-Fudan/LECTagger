import ast
import json
import os
import re


def load_json(filename):
    with open(filename, 'r', encoding='utf-8') as f:
        return json.load(f)


def save_json(data, filename, sort_keys=True):
    dirname = os.path.dirname(filename)
    if not os.path.exists(dirname): os.makedirs(dirname)
    with open(filename, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=4, sort_keys=sort_keys)


def load_txt(filename):
    with open(filename, 'r', encoding='utf-8') as f:
        return f.read()


def save_txt(data, filename):
    dirname = os.path.dirname(filename)
    if not os.path.exists(dirname): os.makedirs(dirname)
    with open(filename, 'w', encoding='utf-8') as f:
        f.write(data)


def load_xlsx(file_path):
    import pandas as pd
    sheets = pd.read_excel(file_path, sheet_name=None)
    return {sheet_name: df.to_dict(orient="records") for sheet_name, df in sheets.items()}


def contain_english(text):
    english_pattern = re.compile('[A-Za-z]')
    return bool(re.search(english_pattern, text))


def contain_chinese(text):
    chinese_pattern = re.compile('[\u4e00-\u9fa5]')
    return bool(re.search(chinese_pattern, text))


def split_sentence(sentences):
    pattern = re.compile(r'[!?;\"。！？；\r\t\n]')
    return pattern.split(sentences)


def invert_dict(d):
    result = {}
    for key, value_list in d.items():
        for v in value_list:
            result.setdefault(v, []).append(key)
    return result


def dedup_dict_values(d):
    return {k: sorted(list(set(v))) for k, v in d.items()}


def combine_name_set(nameset1: set, nameset2):
    for term in nameset2:
        nameset1.add(term)
        nameset1.add(term.lower())


def get_json_result(text):
    if not isinstance(text, str):
        return {}
    text = text.strip()
    text = re.sub(r"^```[a-zA-Z]*\n?", "", text)
    text = re.sub(r"\n?```$", "", text)
    text = text.strip()
    json_match = re.search(r'\{[\s\S]*\}', text)
    if not json_match:
        return {}
    json_str = json_match.group(0).strip()
    json_str = re.sub(r',(\s*[}\]])', r'\1', json_str)
    json_str = json_str.replace('\\"', '"')
    try:
        return json.loads(json_str)
    except json.JSONDecodeError:
        try:
            return ast.literal_eval(json_str)
        except Exception as e:
            return {}


def get_list_result(s: str):
    s_clean = re.sub(r"```json|```", "", s, flags=re.IGNORECASE).strip()
    try:
        return json.loads(s_clean)
    except json.JSONDecodeError:
        return []

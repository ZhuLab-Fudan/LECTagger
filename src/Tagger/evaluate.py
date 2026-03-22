import os
from configs import BASE_DIR, OUTPUT_DIR
from DictLoader import DictLoader
from HPOProcessor import HPOProcessor

hpo_processor = HPOProcessor()
alt_hpo = hpo_processor.invert_alt_dict.data


def document_metric(pre_result, gold_result, altid_json, name=None):
    pred_num, gold_num, all_pre_true = 0, 0, 0
    file_num = 0
    macroP, macroR, macroF = 0, 0, 0
    microP, microR, microF = 0, 0, 0

    for i, pre_id in enumerate(pre_result):
        # s
        doc_pred = pre_result[pre_id]
        if pre_id not in gold_result: continue
        doc_gold = list(set(gold_result[pre_id]['labels']))
        doc_pred = [hpoid if not altid_json.get(hpoid) else altid_json[hpoid][0] for hpoid in doc_pred]
        doc_gold = [hpoid if not altid_json.get(hpoid) else altid_json[hpoid][0] for hpoid in doc_gold]
        tmp_gold = doc_gold.copy()
        file_num += 1
        doc_pre_true = 0
        pred_num += len(doc_pred)
        gold_num += len(doc_gold)
        re_test = []
        for ele in doc_pred:
            if ele in tmp_gold:
                all_pre_true += 1
                doc_pre_true += 1
                tmp_gold.remove(ele)
            else:
                re_test.append(ele)
        if len(doc_pred) == 0 and len(doc_gold) == 0:
            file_num -= 1
            continue
        elif len(doc_pred) == 0 or len(doc_gold) == 0:
            tmp_macroP, tmp_macroR, tmp_macroF = 0, 0, 0
        else:
            tmp_macroP = doc_pre_true / len(doc_pred)
            tmp_macroR = doc_pre_true / len(doc_gold)
            tmp_macroF = 0 if tmp_macroP + tmp_macroR == 0 else 2 * tmp_macroP * tmp_macroR / (tmp_macroP + tmp_macroR)
        macroP += tmp_macroP
        macroR += tmp_macroR
        macroF += tmp_macroF
    if file_num == 0: return
    macroP /= file_num
    macroR /= file_num
    macroF = 0 if macroP + macroR == 0 else 2 * macroP * macroR / (macroP + macroR)

    if pred_num == 0 and gold_num == 0:
        microP, microR, microF = 1, 1, 1
    elif pred_num == 0 and gold_num != 0:
        microP, microR, microF = 0, 0, 0
    elif pred_num != 0 and gold_num == 0:
        microP, microR, microF = 0, 0, 0
    elif pred_num != 0 and gold_num != 0:
        microP = all_pre_true / pred_num
        microR = all_pre_true / gold_num
        microF = 0 if (microP + microR == 0) else (2 * microP * microR / (microP + microR))

    if name: print(name)
    print(f'file num: {file_num}\tgold_num: {gold_num}\tpre_num: {pred_num}\ttotal_pre_true: {all_pre_true}')
    print('miP\tmiR\tmiF\tmaP\tmaR\tmaF')
    print(f'{microP * 100:.2f}%\t{microR * 100:.2f}%\t{microF * 100:.2f}%', end="\t")
    print(f'{macroP * 100:.2f}%\t{macroR * 100:.2f}%\t{macroF * 100:.2f}%')
    return {
        "Micro F1": microF,
        "Macro F1": macroF,
        "gold_num": gold_num,
        "file_num": file_num
    }


def get_subsent_with_boundary(begin, sentences, offsets):
    N = len(offsets)
    for i, (sentence, offset) in enumerate(zip(sentences, offsets)):
        if i < N - 1 and offsets[i] <= begin < offsets[i + 1]: return sentence
        if i == N - 1: return sentence


def get_subsent_with_span(span, sentences, start):
    sentences = sentences[start:]
    for i, sentence in enumerate(sentences):
        if span in sentence: return i + start, sentence
    return 0, ""


def save_predictions(output_dict, gold_result, output_file, id2chpo, id2hpo, altid_json, delete_keys):
    import re
    import itertools
    from configs import SPLIT_CN_COARSE

    pattern = re.compile(SPLIT_CN_COARSE)
    with open(output_file, "w", encoding="utf-8") as f:
        title = ["PRED_ID", "PRED_SPAN", "PRED_HPO", "GOLD_ID", "GOLD_CHPO", "GOLD_HPO", "SCORE", "SENTENCE",
                 "ADD_INFO", "LABEL"]
        f.write("\t".join(title) + "\n")
        for i, key in enumerate(output_dict.keys()):
            if key in delete_keys: continue
            doc_pred = output_dict[key]
            doc_gold, doc_text = gold_result[key]["labels"], gold_result[key]["text"].strip('"')
            gold_list = [hpoid if not altid_json.get(hpoid) else altid_json[hpoid][0] for hpoid in doc_gold]
            sentences = pattern.split(doc_text)
            offsets = [0] + list(itertools.accumulate([len(s) + 1 for s in sentences]))[:-1]
            f.write(gold_result[key]["text"].replace("\n", "|") + "\n")
            tp_list, tn_list, fp_list = [], [], []
            pred_list = []
            for entity in doc_pred["results"]:
                sent = get_subsent_with_boundary(entity["begin"], sentences, offsets)
                span, score = entity["span"], str(round(entity["score"], 2))
                hpo_list, add_info = entity["hpo_list"], entity["add_info"]
                for hpo_id in hpo_list:
                    pred_list.append(hpo_id)
                    chpo = id2chpo.get(hpo_id, [""])[0]
                    hpo = id2hpo.get(hpo_id, [""])[0]
                    label = 'TP' if hpo_id in gold_list else 'FP'
                    tp_list.append("\t".join([hpo_id, span, hpo, hpo_id, chpo, hpo, score, sent, add_info, label]))
            for gold_id in gold_list:
                if gold_id in pred_list: continue
                chpo = id2chpo.get(gold_id, [""])[0]
                hpo = id2hpo.get(gold_id, [""])[0]
                tn_list.append("\t".join(["", "", "", gold_id, chpo, hpo, "", "", "", 'TN']))
            for tp in tp_list: f.write(tp + "\n")
            for fp in fp_list: f.write(fp + "\n")
            for tn in tn_list: f.write(tn + "\n")
            f.write("\n")


def save_baseline_predictions(output_dict, gold_result, output_file, id2chpo, id2hpo, altid_json, delete_keys):
    import re
    from configs import SPLIT_CN_COARSE
    pattern = re.compile(SPLIT_CN_COARSE)
    with open(output_file, "w", encoding="utf-8") as f:
        title = ["PRED_ID", "PRED_SPAN", "PRED_HPO", "GOLD_ID", "GOLD_CHPO", "GOLD_HPO", "SENTENCE", "LABEL"]
        f.write("\t".join(title) + "\n")
        start, last = 0, 0
        for i, key in enumerate(output_dict.keys()):
            if key in delete_keys: continue
            doc_pred = output_dict[key]
            doc_gold, doc_text = gold_result[key]["labels"], gold_result[key]["text"].strip('"')
            gold_list = [hpoid if not altid_json.get(hpoid) else altid_json[hpoid][0] for hpoid in doc_gold]
            sentences = pattern.split(doc_text)
            f.write(gold_result[key]["text"].replace("\n", "|") + "\n")
            tp_list, tn_list, fp_list = [], [], []
            pred_list = []
            if type(doc_pred) is dict and "results" in doc_pred.keys(): doc_pred = doc_pred["results"]
            for entity in doc_pred:
                span = entity.get("span", "")
                idx, sent = get_subsent_with_span(span, sentences, last)
                last = start
                start = idx + 1
                for hpo_id in entity["hpo_list"]:
                    pred_list.append(hpo_id)
                    chpo = id2chpo.get(hpo_id, [""])[0]
                    hpo = id2hpo.get(hpo_id, [""])[0]
                    label = 'TP' if hpo_id in gold_list else 'FP'
                    tp_list.append("\t".join([hpo_id, span, hpo, hpo_id, chpo, hpo, sent, label]))
            for gold_id in gold_list:
                if gold_id in pred_list: continue
                chpo = id2chpo.get(gold_id, [""])[0]
                hpo = id2hpo.get(hpo_id, [""])[0]
                tn_list.append("\t".join(["", "", "", gold_id, chpo, hpo, "", 'FN']))
            for tp in tp_list: f.write(tp + "\n")
            for fp in fp_list: f.write(fp + "\n")
            for tn in tn_list: f.write(tn + "\n")
            f.write("\n")


def get_pre_dict(result_dict, delete_keys=[]):
    pred_dict = {}
    all_spans = []
    for key, hpo_list in result_dict.items():
        if key in delete_keys: continue
        pred_dict[key] = set()
        if type(hpo_list) is dict and 'results' in hpo_list.keys(): hpo_list = hpo_list['results']
        for hpo in hpo_list:
            if hpo.get("span") in all_spans: continue
            if hpo.get("add_info", "") == "relatives": continue
            pred_dict[key].update(hpo["hpo_list"])
        pred_dict[key] = list(pred_dict[key])
    return pred_dict


def evaluate_lec(gold_dict, outdir, delete_keys):
    print("=" * 20 + "\n" + outdir)
    for filename in os.listdir(outdir):
        if filename.endswith(".json") and "output" in filename:
            output_dict = DictLoader(os.path.join(outdir, filename)).data
            pre_dict = get_pre_dict(output_dict, delete_keys=delete_keys)
            document_metric(pre_dict, gold_dict, altid_json=alt_hpo, name='[LecTagger]')
            save_predictions(
                output_dict, gold_dict,
                output_file="../../statistics/LecTagger_results.txt",
                id2chpo=hpo_processor.ori_id2chpo_dict.data,
                id2hpo=hpo_processor.ori_id2hpo_dict.data,
                altid_json=alt_hpo,
                delete_keys=delete_keys
            )


def evaluate_baseline(gold_dict, file_dir, name, delete_keys):
    print("=" * 20 + "\n" + file_dir)
    output_dict = DictLoader(file_dir).data
    pre_dict = get_pre_dict(output_dict, delete_keys)
    document_metric(pre_dict, gold_dict, altid_json=alt_hpo, name=name)
    output_file = "../../statistics/" + name.replace("[", "").replace("]", "") + "_results.txt"
    save_baseline_predictions(
        output_dict, gold_dict,
        output_file=output_file,
        id2chpo=hpo_processor.ori_id2chpo_dict.data,
        id2hpo=hpo_processor.ori_id2hpo_dict.data,
        altid_json=alt_hpo,
        delete_keys=delete_keys
    )


def main():
    from configs import DELETE_KEYS
    thresholds = [0.95]
    dataset = "pedehr"  # "rarebench" | "pedehr"
    suffix = ""
    model_name = "simcse_sup_epoch4_batchfinal"
    if dataset == "pedehr":
        gold_dict = DictLoader(f"../../data/ehr_texts/{dataset}/test_data_new.json").data
        delete_keys = DELETE_KEYS
    else:
        gold_dict = DictLoader(f"../../data/ehr_texts/{dataset}/test_data.json").data
        delete_keys = []
    for th in thresholds:
        evaluate_lec(gold_dict=gold_dict, delete_keys=delete_keys,
                     outdir=os.path.join(OUTPUT_DIR, f"{dataset}/test/step2/{model_name}{suffix}_{str(th)}"))
    #     evaluate_lec(gold_dict=gold_dict, delete_keys=delete_keys,
    #                  outdir=os.path.join(OUTPUT_DIR, f"{dataset}/test_wo_neg/step2/{model_name}{suffix}_{str(th)}"))
    #     evaluate_lec(gold_dict=gold_dict, delete_keys=delete_keys,
    #                  outdir=os.path.join(OUTPUT_DIR, f"{dataset}/test_wo_nested/step2/{model_name}{suffix}_{str(th)}"))
    #     evaluate_lec(gold_dict=gold_dict, delete_keys=delete_keys,
    #                  outdir=os.path.join(OUTPUT_DIR, f"{dataset}/test_wo_all/step2/{model_name}{suffix}_{str(th)}"))


if __name__ == '__main__':
    main()

# eval/eval_semantic.py
# Usage: python eval/eval_semantic.py final_output.json gold_claims.jsonl
import sys, json
from sklearn.metrics import precision_recall_fscore_support, accuracy_score

def main(output_json, gold_file):
    out = json.load(open(output_json))
    pred_map = { r['claim'].strip().lower(): r['verdict'] for r in out['semantic_verification'] }
    y_true = []
    y_pred = []
    with open(gold_file) as f:
        for line in f:
            g = json.loads(line)
            y_true.append(g['label'])
            y_pred.append(pred_map.get(g['claim'].strip().lower(), "UNVERIFIED"))
    print("Accuracy:", accuracy_score(y_true, y_pred))
    labels = ["TRUE","FALSE","UNVERIFIED"]
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, labels=labels, average=None)
    for lab, pp, rr, ff in zip(labels, p, r, f):
        print(lab, "P,R,F1:", pp, rr, ff)

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])

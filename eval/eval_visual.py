# eval/eval_visual.py
# Usage: python eval/eval_visual.py results_list.json visual_gold.csv
import sys, json, pandas as pd
from sklearn.metrics import accuracy_score, roc_auc_score, precision_recall_fscore_support, confusion_matrix

def main(results_json, gold_csv):
    results = json.load(open(results_json))
    df = pd.DataFrame(results)
    gold = pd.read_csv(gold_csv)
    merged = df.merge(gold, left_on="video", right_on="video_filename")
    y_true = (merged['label'] == 'FAKE').astype(int)
    y_score = merged['avg_score'].values
    y_pred = (merged['avg_score'] > 0.5).astype(int)
    print("Accuracy:", accuracy_score(y_true, y_pred))
    print("Precision/Recall/F1:", precision_recall_fscore_support(y_true, y_pred, average='binary'))
    print("ROC AUC:", roc_auc_score(y_true, y_score))
    print("Confusion matrix:\n", confusion_matrix(y_true, y_pred))

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])

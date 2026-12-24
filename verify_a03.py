"""Recheck the linked A03 checkpoint on its recorded held-out rows; no fitting."""
# Chạy lại checkpoint A03 trên đúng tập test 7.500 mẫu đã lưu để đối chiếu khớp metric với metadata.json.
import hashlib
import json
import subprocess
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, log_loss, roc_auc_score
from runtime import ROOT, A03_ROOT, MODELS


# Kiểm tra SHA256 CSV gốc, gọi predict_worker.py suy luận và so sánh 6 metric với metadata A03.
def verify():
    meta = json.loads((MODELS/'metadata.json').read_text())
    path = A03_ROOT/'data/diabetes_risk.csv'
    if hashlib.sha256(path.read_bytes()).hexdigest() != meta['data_sha256']:
        raise ValueError('CSV không trùng dữ liệu ghi trong metadata A03')
    frame = pd.read_csv(path)
    saved = pd.read_csv(A03_ROOT/'reports/test_predictions.csv')
    indices = saved.row_index.to_numpy()
    if len(indices) != meta['test_size'] or len(set(indices)) != len(indices):
        raise ValueError('Danh sách row_index test không khớp kích thước test A03')
    selected = frame.loc[indices, meta['features']]
    rows = selected.astype(object).where(pd.notna(selected), None).to_dict('records')
    truth = frame.loc[indices,'Diabetes_Risk'].map({name:i for i,name in enumerate(meta['classes'])})
    if truth.isna().any():raise ValueError('Nhãn CSV không khớp lớp A03')
    truth = truth.to_numpy(dtype=int)
    worker = subprocess.run([sys.executable,str(ROOT/'predict_worker.py')],
        input=json.dumps(rows,allow_nan=False),text=True,capture_output=True,timeout=120)
    if worker.returncode:raise RuntimeError(worker.stderr[-2000:])
    payload = json.loads(worker.stdout.strip().splitlines()[-1])
    if 'error' in payload:raise RuntimeError(payload['error'])
    scores = np.asarray(payload['scores'])
    predicted = scores.argmax(axis=1)
    metrics = {'Accuracy':accuracy_score(truth,predicted),
        'BalancedAccuracy':balanced_accuracy_score(truth,predicted),
        'MacroF1':f1_score(truth,predicted,average='macro'),
        'WeightedF1':f1_score(truth,predicted,average='weighted'),
        'MacroROC_AUC_OVR':roc_auc_score(truth,scores / scores.sum(axis=1,keepdims=True),multi_class='ovr',average='macro'),
        'LogLoss':log_loss(truth,scores / scores.sum(axis=1,keepdims=True))}
    for key,value in metrics.items():
        tolerance = 1e-5 if key in ('LogLoss','MacroROC_AUC_OVR') else 1e-10
        if abs(value-meta['test_metrics'][key]) >= tolerance:
            raise ValueError(f'Metric không khớp metadata: {key}: chạy lại={value}, metadata={meta["test_metrics"][key]}. Kiểm tra checkpoint/tiền xử lý/danh sách test, không tự sửa metadata.')
    columns = ['score_'+c for c in meta['classes']]
    saved_difference = float(np.max(np.abs(scores-saved[columns].to_numpy()))) if all(c in saved for c in columns) else None
    report_match = bool(saved_difference is not None and saved_difference < 1e-5 and np.array_equal(predicted,saved.y_pred.to_numpy()))
    result={'main_model':'A03 PyTorch MLP','best_epoch':meta['best_epoch'],
        'test_rows':len(rows),'matches_linked_metadata':True,
        'metrics':metrics,'retrained':False,'data_sha256':meta['data_sha256'],
        'checkpoint_sha256':hashlib.sha256((MODELS/'risk_mlp.pt').read_bytes()).hexdigest(),
        'test_row_indices_sha256':hashlib.sha256(np.asarray(indices,dtype='<i8').tobytes()).hexdigest(),
        'saved_report_matches_checkpoint':report_match,'maximum_score_difference_to_saved_report':saved_difference,
        'report_note':('Bảng score test khớp checkpoint.' if report_match else 'Metric khớp metadata; bảng score test đang có có thể thuộc checkpoint trước. Không dùng bảng đó làm score của checkpoint hiện tại.')}
    (ROOT/'evaluation/a03_runtime_verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
    print(json.dumps(result,ensure_ascii=False,indent=2))
    return result

if __name__=='__main__':verify()

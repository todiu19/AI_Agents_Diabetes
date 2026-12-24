"""CPU inference in an isolated process using the unchanged A03 MLP checkpoint."""
# Tiến trình worker chạy suy luận PyTorch CPU độc lập từ checkpoint A03 gốc (tránh xung đột luồng với Streamlit).
import hashlib
import json
import os
import sys
from pathlib import Path
# Giới hạn 1 luồng BLAS/OpenMP để PyTorch CPU chạy ổn định trong subprocess.
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
import torch
from runtime import MODELS, A03_ROOT, external_module, require_file
# Import kiến trúc RiskMLP trực tiếp từ file risk_support.py của bài A03.
RiskMLP = external_module("risk_support", A03_ROOT).RiskMLP
from preprocessing import FittedPreprocessor

ROOT = Path(__file__).resolve().parent

# Kiểm tra SHA256 các artifact A03 so với SOURCE_MANIFEST.json rồi nạp trọng số risk_mlp.pt.
def load_model():
    metadata = json.loads(require_file(MODELS / 'metadata.json').read_text())
    manifest = json.loads((ROOT / 'SOURCE_MANIFEST.json').read_text())
    for name in ['risk_mlp.pt', 'metadata.json', 'preprocessor_state.json']:
        actual = hashlib.sha256(require_file(MODELS / name).read_bytes()).hexdigest()
        if actual != manifest['frozen_model_checksums'][name]:
            raise RuntimeError('Artifact A03 đã đổi: ' + name)
    model = RiskMLP(metadata['input_dim'], metadata['hidden'], metadata['dropout'])
    model.load_state_dict(torch.load(MODELS / 'risk_mlp.pt',
                                    map_location='cpu', weights_only=True))
    model.eval()
    return model

# Tiền xử lý dữ liệu và chạy suy luận theo từng batch 256 mẫu, trả về xác suất softmax 3 lớp.
def run(rows):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.mkldnn.enabled = False
    torch.backends.nnpack.set_flags(False)
    values = FittedPreprocessor().transform(rows)  # B x 27, không thêm chiều kênh như CNN.
    model = load_model()
    with torch.inference_mode():
        output = []
        for start in range(0, len(values), 256):
            logits = model(torch.from_numpy(values[start:start + 256]))
            output.extend(torch.softmax(logits, dim=1).numpy().tolist())
        return output

# Giao tiếp qua stdin/stdout dạng JSON để RiskAgent gọi bằng subprocess.run.
if __name__ == '__main__':
    try:
        result = {'scores': run(json.load(sys.stdin))}
    except Exception as exc:
        result = {'error': str(exc)}
    print(json.dumps(result, ensure_ascii=False))

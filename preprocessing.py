"""Apply the fitted A03 pipeline from portable JSON; never refit at inference."""
# Áp dụng thống kê tiền xử lý đã fit sẵn của A03 từ JSON (tránh lỗi nạp joblib khác phiên bản sklearn).
import json
from pathlib import Path
from runtime import MODELS, require_file
import numpy as np

class FittedPreprocessor:
    # Nạp file preprocessor_state.json chứa median, mean, scale, mode và thứ tự one-hot của tập train A03.
    def __init__(self, path=None):
        path = require_file(Path(path) if path else MODELS / 'preprocessor_state.json')
        self.state = json.loads(Path(path).read_text())
        if self.state['format'] != 'a03-fitted-preprocessor-v1':
            raise ValueError('Unsupported A03 preprocessing state')

    # Biến đổi danh sách dict hồ sơ thành ma trận float32 kích thước (B, 27) để đưa vào RiskMLP.
    def transform(self, rows):
        s = self.state
        if not rows:
            raise ValueError('Cần ít nhất một hồ sơ')
        # 1. Xử lý 10 biến số: chuyển ô thiếu thành NaN, điền bằng median train rồi chuẩn hóa Z-score.
        numbers = np.asarray([
            [np.nan if row.get(k) is None or row.get(k) == '' else float(row[k])
             for k in s['numeric']] for row in rows], dtype=np.float64)
        if np.isinf(numbers).any():
            raise ValueError('Chỉ số cần hữu hạn')
        numbers = np.where(np.isnan(numbers), np.asarray(s['numeric_medians']), numbers)
        numbers = (numbers - np.asarray(s['numeric_means'])) / np.asarray(s['numeric_scales'])
        # 2. Xử lý 6 biến phân loại: điền bằng mode train rồi mã hóa One-Hot đúng thứ tự đã học.
        encoded = []
        for j, key in enumerate(s['categorical']):
            values = []
            for row in rows:
                value = row.get(key)
                missing = value is None or value == '' or (
                    isinstance(value, (float, np.floating)) and np.isnan(value))
                values.append(s['categorical_modes'][j] if missing else value)
            # Same handle_unknown='ignore' behavior as the original fitted encoder.
            encoded.append(np.asarray([[float(v == cat) for cat in s['categories'][j]]
                                       for v in values], dtype=np.float64))
        # 3. Ghép 10 cột số + 17 cột one-hot thành đầu vào 27 chiều dạng float32.
        result = np.concatenate([numbers, *encoded], axis=1)
        if result.shape[1] != s['input_dim']:
            raise ValueError('Sai số chiều sau tiền xử lý A03')
        return result.astype(np.float32)

"""RL-controlled tool orchestration with explicit agent results and per-session context."""
# Hệ thống đa agent điều phối bằng Q-learning với kết quả minh bạch và ngữ cảnh riêng theo từng phiên chat.
from dataclasses import dataclass, field
import json
import math
import re
import subprocess
import sys
import unicodedata
from runtime import ROOT, load_schema

SCHEMA = load_schema()
LABELS = {"Low": "Thấp", "Moderate": "Trung bình", "High": "Cao"}
FIELD_LABELS = {
    "Age": "Tuổi (năm)", "BMI": "BMI (kg/m²)",
    "Blood_Glucose": "Blood Glucose — giá trị theo schema CSV",
    "HbA1c": "HbA1c — giá trị theo schema CSV",
    "Fasting_Blood_Sugar": "Fasting Blood Sugar — giá trị theo schema CSV",
    "Insulin_Level": "Insulin Level — giá trị theo schema CSV",
    "Blood_Pressure_Systolic": "Huyết áp tâm thu (mmHg)",
    "Blood_Pressure_Diastolic": "Huyết áp tâm trương (mmHg)",
    "Sleep_Hours": "Giờ ngủ mỗi ngày", "Exercise_Hours_Per_Week": "Giờ tập mỗi tuần",
    "Gender": "Giới tính", "Physical_Activity_Level": "Mức vận động",
    "Smoking_Status": "Hút thuốc", "Alcohol_Consumption": "Rượu bia",
    "Family_History_Diabetes": "Tiền sử gia đình", "Sugar_Intake_Level": "Lượng đường trong chế độ ăn",
}

# Bỏ dấu tiếng Việt và đưa về chữ thường để parser bắt từ khóa/tên trường ổn định hơn.
def normalize(text):
    value = unicodedata.normalize("NFD", text.lower().replace("đ", "d"))
    return "".join(c for c in value if unicodedata.category(c) != "Mn")

# Trạng thái lưu trữ riêng cho mỗi phiên trò chuyện (mã bệnh nhân mẫu, 16 chỉ số, kết quả phân loại gần nhất).
@dataclass
class ConversationState:
    patient_id: int | None = None
    values: dict = field(default_factory=dict)
    prediction: dict | None = None

# Agent kiểm tra tính hợp lệ của 16 trường đầu vào và trích xuất cặp field=value từ tin nhắn.
class InputAgent:
    """Validate the A03 schema and report missing/range issues before inference."""
    # Kiểm tra kiểu, tính hữu hạn, số nguyên của tuổi, quan hệ tâm thu >= tâm trương và danh mục hợp lệ.
    def validate(self, values):
        row = {}
        for key in SCHEMA["features"]:
            value = values.get(key)
            if value is None or value == "":
                row[key] = None
            elif key in SCHEMA["numeric"]:
                number = float(value)
                if not math.isfinite(number) or number < 0:
                    raise ValueError(f"{key}: cần số hữu hạn không âm.")
                if key not in ("Sleep_Hours", "Exercise_Hours_Per_Week") and number == 0:
                    raise ValueError(f"{key}: dùng ô chưa có thay cho số 0.")
                if key == "Age" and not number.is_integer():
                    raise ValueError("Tuổi cần là số nguyên.")
                row[key] = number
            elif value in SCHEMA["categories"][key]:
                row[key] = value
            else:
                raise ValueError(f"{key}: giá trị ngoài danh sách huấn luyện.")
        if all(v is None for v in row.values()):
            raise ValueError("Cần nhập ít nhất một chỉ số; tốt nhất cung cấp đủ 16 trường.")
        a, b = row["Blood_Pressure_Systolic"], row["Blood_Pressure_Diastolic"]
        if a is not None and b is not None and a < b:
            raise ValueError("Tâm thu thấp hơn tâm trương. Kiểm tra lại hai giá trị.")
        return row

    # Chỉ trích xuất các cặp "tên_trường=giá_trị" hoặc "tên_trường:giá_trị" tường minh để điền nháp lên form.
    def extract(self, text):
        """Only explicit field=value pairs are accepted. UI asks for confirmation."""
        aliases = {normalize(k).replace("_", " "): k for k in SCHEMA["features"]}
        aliases.update({"tuoi": "Age", "glucose": "Blood_Glucose", "duong huyet": "Blood_Glucose",
                        "bmi": "BMI", "hba1c": "HbA1c", "tam thu": "Blood_Pressure_Systolic",
                        "tam truong": "Blood_Pressure_Diastolic"})
        values = {}
        for name, raw in re.findall(r"([\wÀ-ỹ _]+)\s*[:=]\s*([^;\n]+)", text):
            key = aliases.get(normalize(name.strip()).replace("_", " "))
            if key:
                value = raw.strip()
                if key in SCHEMA["numeric"]:
                    if not re.fullmatch(r"\d+(?:[.,]\d+)?", value):
                        raise ValueError("Chỉ nhập số cho " + key + "; xác nhận đơn vị trong form.")
                    value = float(value.replace(",", "."))
                values[key] = value
        return values

# Agent tra cứu hồ sơ bệnh nhân mẫu trong Neo4j theo Patient_ID.
class PatientAgent:
    def __init__(self, graph):
        self.graph = graph

    def lookup(self, patient_id):
        return self.graph.patient(patient_id)

# Agent chạy phân loại nguy cơ (A03 MLP) và phân tích độ nhạy khi thay từng biến số bằng trung vị train.
class RiskAgent:
    def __init__(self, runner=None):
        self.runner = runner or self._worker

    # Chạy predict_worker.py trong tiến trình riêng qua stdin/stdout JSON để cách ly PyTorch CPU.
    def _worker(self, rows):
        process = subprocess.run(
            [sys.executable, str(ROOT / "predict_worker.py")],
            input=json.dumps(rows), capture_output=True, text=True, timeout=120,
        )
        if process.returncode:
            raise RuntimeError("Worker phân loại thất bại: " + process.stderr[-1000:])
        output = json.loads(process.stdout.strip().splitlines()[-1])
        if "error" in output:
            raise RuntimeError(output["error"])
        return output["scores"]

    # Kiểm tra đầu vào, chạy A03 MLP, gắn nhãn lớp có điểm softmax cao nhất và liệt kê trường thiếu/ngoài train.
    def predict(self, values):
        row = InputAgent().validate(values)
        probabilities = self.runner([row])[0]
        index = max(range(len(probabilities)), key=probabilities.__getitem__)
        return {
            "predicted_class": SCHEMA["classes"][index],
            "scores": dict(zip(SCHEMA["classes"], probabilities)),
            "model": "A03 PyTorch MLP", "values": row,
            "imputed_fields": [k for k, v in row.items() if v is None],
            "outside_train_range": [
                k for k in SCHEMA["numeric"] if row[k] is not None
                and not SCHEMA["ranges"][k]["min"] <= row[k] <= SCHEMA["ranges"][k]["max"]
            ],
        }

    # Đo độ nhạy mô hình bằng cách thay lần lượt từng biến số bằng trung vị train rồi chạy suy luận cả batch.
    def explain(self, prediction, target_class=None):
        """Sensitivity against training medians, not a causal explanation."""
        original = prediction["values"]
        keys = [k for k in SCHEMA["numeric"] if original[k] is not None]
        rows = [original]
        for key in keys:
            changed = dict(original)
            changed[key] = SCHEMA["numeric_medians"][key]
            rows.append(changed)
        scores = self.runner(rows)
        target_class = target_class or prediction["predicted_class"]
        target = SCHEMA["classes"].index(target_class)
        return sorted([
            {"field": key, "value": original[key], "reference": SCHEMA["numeric_medians"][key],
             "target_class": target_class, "original_score": scores[0][target],
             "reference_score": scores[i + 1][target],
             "score_change": scores[0][target] - scores[i + 1][target]}
            for i, key in enumerate(keys)
        ], key=lambda r: abs(r["score_change"]), reverse=True)

# Agent kết nối tới KnowledgeAssistant của bài KG & RAG (Neo4j + Qwen) và truyền kèm ngữ cảnh hồ sơ.
class RAGAgent:
    def __init__(self, graph):
        self.graph = graph

    def answer(self, question, k=3, exact=False, mode="hybrid", personal_context=None):
        from runtime import rag_service
        return rag_service(self.graph).answer(
            question, domain="diabetes", mode=mode, k=k, exact=exact, personal_context=personal_context)

# Agent điều phối trung tâm: nhận diện trạng thái đầu vào bằng luật, dùng Q-table chọn hành động rồi thực thi.
class SupervisorAgent:
    """Intent/context become observations; the learned Q-table chooses tools."""
    def __init__(self, graph, risk=None, rag=None, policy=None):
        from qlearning_routing import RoutingPolicy
        self.patient = PatientAgent(graph)
        self.risk = risk or RiskAgent()
        self.rag = rag or RAGAgent(graph)
        self.input = InputAgent()
        self.policy = policy or RoutingPolicy()

    def handle(self, question, state, *, confirmed_values=None, k=3, exact=False, mode="hybrid"):
        from qlearning_routing import allowed_actions
        trace = []
        result = {"answer": "", "sources": [], "trace": trace, "prediction": None, "routing": []}
        def record(agent, action, detail):
            trace.append({"agent": agent, "action": action, "detail": detail})
        record("SupervisorAgent", "Nhận yêu cầu", question)
        # Bước 1: Chuẩn hóa câu hỏi và nhận diện ý định + thực thể bằng tập luật/regex.
        text = normalize(question)
        patient_match = re.search(r"(?:ho so|benh nhan|patient)(?:\s+(?:mau|so|id))*\s*#?\s*(\d+)", text)
        wants_risk = any(t in text for t in ["phan loai", "du doan", "danh gia nguy co", "chan doan"])
        wants_influence = any(t in text for t in ["anh huong", "chi so nao", "dong gop", "gay nguy co", "lam tang nguy co"])
        high_target = wants_influence and any(t in text for t in ["nguy co cao", "tang nguy co", "lop high", "lop cao"])
        followup = any(t in text for t in ["ket qua nay", "ket qua cua toi", "giai thich ket qua"])
        extracted = self.input.extract(question) if confirmed_values is None else {}
        pending = None
        # Recognize state, not an action. Tool selection below comes from Q(s,a).
        # Ánh xạ câu hỏi + trạng thái phiên hiện tại thành 1 trong 11 trạng thái quan sát (stage) của MDP.
        if confirmed_values is not None:
            pending = self.input.validate(confirmed_values)
            stage = "confirmed_input"
            record("InputAgent", "Xác nhận chỉ số", {"available": sum(v is not None for v in pending.values())})
        elif patient_match:
            stage = "patient_classify" if wants_risk else "patient_lookup"
        elif wants_influence or followup:
            stage = ("influence_ready" if wants_influence else "followup_ready") if state.prediction else "needs_prediction"
        elif wants_risk or extracted:
            stage = "risk_request"
        else:
            stage = "knowledge_question"
        sample_pending = False
        # Bước 2: Vòng lặp điều phối tối đa 6 bước; mỗi bước hỏi Q-table chọn 1 công cụ và chuyển stage tiếp theo.
        for _ in range(6):
            decision = self.policy.choose(stage)
            action = decision["action"]
            # Validate independently even for an injected/corrupt policy.
            # Kiểm tra lại điều kiện tiên quyết độc lập với Q-table để đảm bảo an toàn.
            if action not in allowed_actions(stage):
                raise RuntimeError(f"Policy yêu cầu hành động chưa đủ điều kiện: {stage} → {action}")
            result["routing"].append(decision)
            record("RoutingPolicy", "Q-learning chọn hành động", decision)
            if action == "open_form":
                prefix = "Chưa có kết quả phân loại để giải thích. " if stage == "needs_prediction" else ""
                result.update(open_form=True, draft=pending or extracted or dict(state.values),
                              answer=prefix + "Kiểm tra các giá trị, đơn vị và bổ sung trường còn thiếu, rồi xác nhận phân loại.")
                record("InputAgent", "Mở form kiểm tra", extracted)
                return result
            if action == "lookup":
                if patient_match is None:
                    raise RuntimeError("Không được tra hồ sơ khi chưa có Patient_ID.")
                pid = int(patient_match.group(1))
                profile = self.patient.lookup(pid)
                record("PatientAgent", "Tra cứu Neo4j", {"Patient_ID": pid})
                state.patient_id, state.values, state.prediction = pid, {
                    key: profile.get(key) for key in SCHEMA["features"]}, None
                result["profile"] = state.values
                if wants_risk:
                    pending = self.input.validate(state.values)
                    sample_pending = True
                    # Sau khi lấy xong hồ sơ mẫu cần phân loại, chuyển stage để RL chọn predict ở bước kế.
                    stage = "sample_ready"
                    continue
                result["answer"] = f"Đã lấy hồ sơ mẫu #{pid}. Bạn có thể yêu cầu phân loại hoặc mở form để kiểm tra chỉ số."
                return result
            if action == "predict":
                # Không cho phép chạy model nếu chưa có hồ sơ xác nhận hoặc hồ sơ mẫu được yêu cầu phân loại.
                if pending is None or (confirmed_values is None and not sample_pending):
                    raise RuntimeError("Chưa có hồ sơ được xác nhận hoặc hồ sơ mẫu được yêu cầu phân loại.")
                prediction = self.risk.predict(pending)
                state.values, state.prediction = pending, prediction
                if not sample_pending:state.patient_id = None
                pending = None  # Xóa pending sau khi dùng để tránh suy đoán lặp lại trên một lần xác nhận.
                result["prediction"] = prediction
                record("RiskAgent", "Phân loại", prediction["scores"])
                result["answer"] = "Mức nguy cơ theo mô hình: **" + LABELS[prediction["predicted_class"]] + "**."
                # Phân loại xong thì chuyển sang prediction_ready để RL gọi tiếp rag giải thích có nguồn.
                stage = "prediction_ready"
                continue
            if action == "explain":
                if state.prediction is None:
                    raise RuntimeError("Chưa có kết quả để giải thích.")
                if wants_influence:
                    self._explain_influence(result, state, high_target, record)
                    if not result.get("sensitivity"):return result
                    fields = ", ".join(r["field"] for r in result["sensitivity"][:3])
                    question = f"{question} Giải thích ý nghĩa các chỉ số {fields} theo tài liệu tiểu đường."
                else:
                    result["prediction"] = state.prediction
                    result["answer"] = "Kết quả đang được giải thích thuộc hồ sơ vừa xác nhận trong phiên này."
                    record("RiskAgent", "Đọc kết quả trong phiên", {"predicted_class": state.prediction["predicted_class"]})
                # Chuyển sang explanation_ready để bước sau RL gọi rag bổ sung kiến thức tài liệu.
                stage = "explanation_ready"
                continue
            if action == "rag":
                return self._answer_rag(result, state, question, followup, k, exact, mode, record)
        raise RuntimeError("Điều phối vượt quá 6 bước; dừng để tránh gọi công cụ lặp.")

    # Tính và định dạng câu trả lời độ nhạy (xét riêng lớp High nếu người dùng hỏi yếu tố làm tăng nguy cơ cao).
    def _explain_influence(self, result, state, high_target, record):
        target_class = "High" if high_target else state.prediction["predicted_class"]
        sensitivity = self.risk.explain(state.prediction, target_class=target_class)
        result["sensitivity"] = sensitivity
        record("RiskAgent", "Đo độ nhạy mô hình", sensitivity[:3])
        if not sensitivity:
            result["answer"] = "Chưa có chỉ số số học đã nhập để đo độ nhạy."
            return result
        target_name = LABELS[target_class]
        if high_target:
            ranked = sorted([r for r in sensitivity if r["score_change"] > 1e-7],
                            key=lambda r: r["score_change"], reverse=True)
            result["answer"] = (
                "Các chỉ số đang làm điểm lớp **Cao** lớn hơn so với khi thay riêng từng chỉ số "
                "bằng trung vị train:\n\n" if ranked else
                "Trong các biến số đã nhập, chưa thấy biến làm tăng điểm lớp **Cao** so với trung vị train.\n\n"
            )
        else:
            ranked = sensitivity
            result["answer"] = f"Trên hồ sơ vừa xác nhận, các chỉ số ảnh hưởng nhiều nhất đến điểm lớp **{target_name}** là:\n\n"
        for r in ranked[:3]:
            result["answer"] += (
                f"- **{FIELD_LABELS[r['field']]}**: bạn nhập **{r['value']:g}**, "
                f"mốc so sánh **{r['reference']:g}**; chênh lệch điểm **{r['score_change']:+.4f}**.\n"
            )
        result["answer"] += (
            "\nDấu + nghĩa là điểm lớp đang xét cao hơn mốc thay thế; dấu − là thấp hơn. "
            "Đây là độ nhạy của model khi thay một biến, không chứng minh chỉ số gây bệnh "
            "và không phải phần trăm đóng góp. Chỉ xét các biến số bạn đã cung cấp."
        )

    # Đóng gói ngữ cảnh hồ sơ trong phiên (personal_context) và gọi RAGAgent; giữ kết quả A03 ngay cả khi RAG lỗi.
    def _answer_rag(self, result, state, question, followup, k, exact, mode, record):
        if (result["prediction"] or followup) and state.prediction is not None:
            label = state.prediction["predicted_class"]
            question = (
                f"{question}\nKết quả mô hình trên dataset tổng hợp: {label}. "
                "Giải thích ý nghĩa chung của phân loại nguy cơ tiểu đường. "
                "Không tự suy ra chỉ số gây ra nhãn nếu chưa có phân tích mô hình."
            )
        personal_context = None
        if state.values:
            personal_context = {
                "confirmed_profile": state.values,
                "profile_origin": "sample_dataset" if state.patient_id is not None else "user_confirmed",
                "patient_id": state.patient_id,
                "prediction": ({key: state.prediction[key] for key in ("predicted_class", "scores", "model", "imputed_fields")}
                               if state.prediction else None),
                "sensitivity": result.get("sensitivity", []),
            }
            record("SupervisorAgent", "Dùng hồ sơ trong phiên", {
                "available_fields": [key for key, value in state.values.items() if value is not None],
                "has_prediction": state.prediction is not None,
            })
        try:
            evidence_answer = self.rag.answer(question, k=k, exact=exact, mode=mode,
                                             personal_context=personal_context)
            record("RAGAgent", "Truy xuất và tổng hợp", {
                "k": k, "exact": exact, "sources": [h.get("source_id") for h in evidence_answer["sources"]]})
            result["answer"] = (result["answer"] + "\n\n" + evidence_answer["answer"]).strip()
            result["sources"] = evidence_answer["sources"]
        except Exception as exc:
            record("RAGAgent", "Chưa hoàn tất", str(exc))
            result["answer"] = (result["answer"] + "\n\nChưa lấy được lời giải thích có nguồn: " + str(exc)).strip()
        return result

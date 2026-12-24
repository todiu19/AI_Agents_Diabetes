"""Links to the existing A03 and KG & RAG assignments; never builds artifacts."""
# Liên kết tới thư mục bài A03 và bài KG & RAG có sẵn; không sao chép model hay tự build lại KB.
import importlib
import json
import os
import sys
from pathlib import Path
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
# Final/project/Diabetes_MultiAgent/runtime.py -> Final
FINAL_ROOT = ROOT.parents[1]

# Đọc đường dẫn từ biến môi trường (ưu tiên tính từ thư mục chứa app.py nếu là đường dẫn tương đối).
def resolve_setting(name, default):
    value = os.getenv(name)
    path = Path(value).expanduser() if value else default
    if not path.is_absolute():
        path = ROOT / path
    return path.resolve()

# Project settings take precedence over the shared KG settings.
# Nạp .env của project trước (override=True), sau đó mới nạp .env dùng chung của KG_RAG_Neo4j.
load_dotenv(ROOT / ".env", override=True)
A03_ROOT = resolve_setting("A03_ROOT", FINAL_ROOT / "A03_Diabetes_50000")
KG_RAG_ROOT = resolve_setting("KG_RAG_ROOT", FINAL_ROOT / "KG_RAG_Neo4j")
load_dotenv(KG_RAG_ROOT / ".env", override=False)
MODELS = A03_ROOT / "models"


# Kiểm tra tệp liên kết tồn tại trước khi đọc/import.
def require_file(path):
    if not path.is_file():
        raise FileNotFoundError(f"Thiếu tệp liên kết: {path}. Kiểm tra cấu trúc Final và A03_ROOT/KG_RAG_ROOT trong .env.")
    return path


# Import động module từ thư mục bài gốc và xác nhận __file__ để tránh nạp nhầm module từ bài khác.
def external_module(name, root):
    expected = require_file(root / (name + ".py"))
    if name in sys.modules:
        origin = Path(getattr(sys.modules[name], "__file__", "")).resolve()
        if origin != expected:
            raise RuntimeError(f"Module {name} đang được nạp từ {origin}, cần {expected}. Khởi động lại app/kernel để tránh trộn các bài.")
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    module = importlib.import_module(name)
    if Path(module.__file__).resolve() != expected:
        raise RuntimeError(f"Sai nguồn module {name}: {module.__file__}")
    return module


# Đọc cấu hình 16 đặc trưng, trung vị train, phạm vi min/max và 1 dòng mẫu từ bài A03.
def load_schema():
    import pandas as pd
    meta = json.loads(require_file(MODELS / "metadata.json").read_text())
    state = json.loads(require_file(MODELS / "preprocessor_state.json").read_text())
    example = pd.read_csv(require_file(A03_ROOT / "data/diabetes_risk.csv"), nrows=1)
    row = example.astype(object).where(pd.notna(example), None).iloc[0].to_dict()
    return {"features": meta["features"], "numeric": meta["numeric_features"],
            "categorical": meta["categorical_features"], "classes": meta["classes"],
            "input_dim": meta["input_dim"], "categories": meta["categories"],
            "ranges": meta["training_ranges"],
            "numeric_medians": dict(zip(state["numeric"], state["numeric_medians"])),
            "example": {key: row[key] for key in meta["features"]}}


# Mở kết nối Neo4j thông qua GraphStore của bài KG_RAG_Neo4j.
def connect_kb():
    password = os.getenv("NEO4J_PASSWORD", "").strip()
    if not password or password == "replace_with_your_password":
        raise RuntimeError("Chưa có mật khẩu Neo4j. Điền NEO4J_PASSWORD trong .env của project hoặc KG_RAG_Neo4j rồi khởi động lại app.")
    external_module("config", KG_RAG_ROOT)
    return external_module("graph_store", KG_RAG_ROOT).GraphStore()


# Khởi tạo bộ trợ lý RAG (Encoder + Retriever + KnowledgeAssistant) từ KG_RAG_Neo4j.
def rag_service(graph):
    import inspect
    for name in ("config", "graph_store", "embedding", "retrieval", "assistant"):
        external_module(name, KG_RAG_ROOT)
    from embedding import Encoder
    from retrieval import Retriever
    from assistant import KnowledgeAssistant
    # Đảm bảo assistant.py đã được vá để nhận ngữ cảnh hồ sơ cá nhân (personal_context).
    if "personal_context" not in inspect.signature(KnowledgeAssistant.answer).parameters:
        raise RuntimeError("Code KG & RAG chưa nhận ngữ cảnh hồ sơ. Ghép bản vá assistant.py đi kèm vào KG_RAG_Neo4j; không cần build lại KB.")
    return KnowledgeAssistant(Retriever(graph, Encoder()), graph)

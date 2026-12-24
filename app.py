"""Chat with a per-session profile and a separate evidence panel."""
# Giao diện web Streamlit của trợ lý tiểu đường: quản lý hồ sơ theo phiên và hiển thị bằng chứng bên phải.
import copy
import json
import streamlit as st
import pandas as pd
from agents import ConversationState, SupervisorAgent, SCHEMA, FIELD_LABELS, LABELS
from runtime import ROOT, A03_ROOT, KG_RAG_ROOT, MODELS, connect_kb

st.set_page_config(page_title="Trợ lý tiểu đường", page_icon="💬", layout="wide")
# Keep native Streamlit colors in both light and dark themes.

# Cache kết nối Neo4j để dùng chung giữa các lần rerun của Streamlit.
@st.cache_resource
def graph():
    return connect_kb()

# Proxy trì hoãn việc mở Neo4j: chỉ kết nối khi PatientAgent hoặc RAGAgent thực sự truy cập.
class LazyGraph:
    """Open Neo4j only for patient lookup or RAG, never to open the input form."""
    def __getattr__(self, name):
        return getattr(graph(), name)

# Khởi tạo trạng thái riêng cho phiên chat hiện tại (hồ sơ, lịch sử tin nhắn, trạng thái form).
if "context" not in st.session_state:
    st.session_state.context = ConversationState()
    st.session_state.messages = []
    st.session_state.form_open = False
    st.session_state.draft = {}


# Xóa các widget nhập liệu cũ trong session_state trước khi mở form mới hoặc reset phiên.
def clear_form_widgets():
    for key in list(st.session_state):
        if key.startswith(("known_", "value_")) or key == "profile_acknowledged":
            del st.session_state[key]


# Gửi câu hỏi (hoặc hồ sơ đã xác nhận) qua SupervisorAgent, lưu kết quả + bản chụp hồ sơ vào lịch sử chat.
def process(question, confirmed_values=None):
    try:
        result = SupervisorAgent(LazyGraph()).handle(
            question, st.session_state.context, confirmed_values=confirmed_values,
            k=k, exact=exact, mode=mode)
        # Lưu bản chụp (snapshot) hồ sơ đúng tại lượt trả lời này để cột phải hiển thị chính xác.
        result["profile_snapshot"] = copy.deepcopy(st.session_state.context.values)
        st.session_state.messages.extend([
            {"role": "user", "content": question},
            {"role": "assistant", "content": result["answer"], "result": result},
        ])
        # Nếu RL chọn mở form, chuẩn bị giá trị nháp và bật hiển thị form.
        if result.get("open_form"):
            clear_form_widgets()
            st.session_state.draft = result["draft"]
            st.session_state.form_open = True
        return True
    except Exception as exc:
        st.session_state.messages.extend([
            {"role": "user", "content": question},
            {"role": "assistant", "content": "Chưa xử lý được yêu cầu: " + str(exc), "result": {}},
        ])
        return False


# Thanh bên (Sidebar): nút reset phiên, điều hướng trang và tùy chọn truy xuất RAG.
with st.sidebar:
    st.title("Trợ lý tiểu đường")
    if st.button("＋ Cuộc trò chuyện mới", use_container_width=True):
        clear_form_widgets()
        st.session_state.context = ConversationState()
        st.session_state.messages = []
        st.session_state.form_open = False
        st.session_state.draft = {}
        st.rerun()
    page = st.radio("Không gian", ["Trò chuyện", "Kho tri thức", "Đánh giá"])
    with st.expander("Cài đặt truy xuất"):
        k = st.slider("Top K ban đầu", 1, 10, 3)
        mode = st.selectbox("Truy xuất", ["hybrid", "vector", "tfidf"],
            format_func=lambda m: {"hybrid": "Vector + quan hệ KG", "vector": "Vector embedding", "tfidf": "TF-IDF"}[m])
        exact = st.checkbox("Tính cosine cho toàn bộ chunk", value=False, disabled=mode == "tfidf")
        st.caption("Hybrid bổ sung tối đa 3 chunk qua MENTIONS.")
    st.caption("Điều phối đang dùng: Q-learning · chạy policy đã học.")
    st.caption("Model phân loại: MLP PyTorch A03.")
    with st.expander("Liên kết bài gốc"):
        st.caption("A03: " + str(A03_ROOT))
        st.caption("KG & RAG: " + str(KG_RAG_ROOT))
    st.caption("Hồ sơ chỉ giữ trong phiên này; Cuộc trò chuyện mới sẽ xóa ngữ cảnh.")


# Hiển thị kết quả phân loại của A03 MLP: nhãn dự đoán, điểm softmax, trường điền thiếu và cảnh báo ngoài miền train.
def render_prediction(prediction):
    st.metric("Mức nguy cơ theo mô hình", LABELS[prediction["predicted_class"]])
    st.dataframe(pd.DataFrame(prediction["scores"].items(), columns=["Lớp", "Điểm softmax"]), hide_index=True)
    if prediction["imputed_fields"]:
        st.caption("Ô thiếu được điền theo train: " + ", ".join(FIELD_LABELS[key] for key in prediction["imputed_fields"]))
    if prediction["outside_train_range"]:
        st.warning("Ngoài phạm vi train: " + ", ".join(prediction["outside_train_range"]))
    st.caption("Điểm softmax là điểm của model, chưa phải xác suất mắc bệnh đã hiệu chỉnh.")


# Hiển thị form nhập 16 chỉ số ngay trong khung chat; bắt buộc người dùng tick xác nhận trước khi phân loại.
def render_form():
    with st.chat_message("assistant"):
        st.markdown("#### Nhập và xác nhận chỉ số")
        st.caption("Chỉ chọn Có khi bạn có kết quả. Các ô còn thiếu sẽ được điền bằng thống kê train và được báo rõ. Đối chiếu đơn vị với schema nguồn.")
        with st.form("measurements"):
            values = {}
            cols = st.columns(2)
            draft = st.session_state.draft
            for i, key in enumerate(SCHEMA["numeric"]):
                col = cols[i % 2]
                known = col.checkbox("Có " + FIELD_LABELS[key], value=draft.get(key) is not None, key="known_" + key)
                initial = draft.get(key)
                value = col.number_input(FIELD_LABELS[key], min_value=0.0,
                    value=float(SCHEMA["numeric_medians"][key] if initial is None else initial), key="value_" + key)
                values[key] = value if known else None
            for i, key in enumerate(SCHEMA["categorical"]):
                options = ["Chưa có"] + SCHEMA["categories"][key]
                selected = draft.get(key, "Chưa có")
                value = cols[i % 2].selectbox(FIELD_LABELS[key], options,
                    index=options.index(selected) if selected in options else 0, key="value_" + key)
                values[key] = None if value == "Chưa có" else value
            acknowledged = st.checkbox("Tôi đã kiểm tra giá trị và đơn vị; hiểu giới hạn dữ liệu tổng hợp.", key="profile_acknowledged")
            submitted = st.form_submit_button("Gửi hồ sơ và đánh giá", type="primary")
        if submitted:
            if not acknowledged:
                st.warning("Hãy kiểm tra và xác nhận trước khi gửi.")
            else:
                with st.spinner("Đang phân loại hồ sơ và truy xuất tài liệu…"):
                    ok = process("Đánh giá nguy cơ từ hồ sơ tôi vừa xác nhận", values)
                if ok:
                    st.session_state.form_open = False
                st.rerun()
        if st.button("Đóng form", key="close_form"):
            st.session_state.form_open = False
            st.rerun()


# Trang 1: Giao diện trò chuyện (cột trái) + bảng bằng chứng/nguồn/RL trace (cột phải).
if page == "Trò chuyện":
    st.title("Trò chuyện với trợ lý")
    st.caption("Đánh giá nguy cơ theo dataset tổng hợp và hỏi đáp có nguồn; không thay thế chẩn đoán y khoa.")
    question = st.chat_input("Nhắn tin… Ví dụ: Đánh giá nguy cơ mắc bệnh của tôi")
    if question:
        with st.spinner("Các agent đang xử lý…"):
            process(question)
        st.rerun()
    chat, evidence = st.columns([2.1, 1], gap="large")
    with chat:
        if not st.session_state.messages:
            st.markdown("### Tôi có thể hỗ trợ bạn như thế nào?")
            st.write("Yêu cầu đánh giá nguy cơ để nhập chỉ số, hoặc hỏi kiến thức về tiểu đường. Sau khi có kết quả, bạn có thể hỏi tiếp về chính hồ sơ vừa gửi.")
        actions = st.columns(2)
        if actions[0].button("Nhập chỉ số của tôi", use_container_width=True):
            process("Đánh giá nguy cơ mắc bệnh của tôi")
            st.rerun()
        with actions[1].popover("Dùng hồ sơ mẫu", use_container_width=True):
            pid = st.number_input("Patient_ID", min_value=1, value=1)
            if st.button("Phân loại hồ sơ mẫu"):
                process(f"Phân loại hồ sơ mẫu số {pid} và giải thích kết quả")
                st.rerun()
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
                result = message.get("result", {})
                if result.get("prediction"):
                    render_prediction(result["prediction"])
                if result.get("sensitivity"):
                    with st.expander("Chi tiết độ nhạy trên hồ sơ này"):
                        st.dataframe(pd.DataFrame(result["sensitivity"]), hide_index=True)
        # Chỉ hiển thị các nút hỏi tiếp khi chưa mở form và đã có kết quả phân loại trong phiên.
        if st.session_state.form_open:
            render_form()
        elif st.session_state.context.prediction:
            followups = st.columns(2)
            for col, label in zip(followups, ["Chỉ số nào ảnh hưởng nhiều nhất?", "Chỉ số nào làm tăng nguy cơ cao?"]):
                if col.button(label, use_container_width=True):
                    process(label)
                    st.rerun()
    # Cột phải: hiển thị đoạn nguồn RAG, snapshot hồ sơ, quyết định RL và trace của từng lượt trả lời.
    with evidence:
        st.subheader("Nguồn & hồ sơ")
        replies = [m for m in st.session_state.messages if m["role"] == "assistant"]
        if not replies:
            st.info("Nguồn tham khảo sẽ xuất hiện ở đây sau khi trợ lý trả lời.")
        else:
            index = st.selectbox("Xem bằng chứng của câu trả lời", range(len(replies)), index=len(replies)-1,
                format_func=lambda i: f"Lượt {i+1}: " + replies[i]["content"][:60])
            result = replies[index].get("result", {})
            sources = result.get("sources", [])
            if sources:
                st.caption(f"{len(sources)} đoạn bằng chứng được truy xuất cho lượt này.")
                for i, hit in enumerate(sources, 1):
                    with st.expander(f"[{i}] " + (hit.get("title") or hit.get("source_id") or "Nguồn")):
                        st.write(hit.get("text", ""))
                        if str(hit.get("url", "")).startswith(("http://", "https://")):
                            st.link_button("Đọc nguồn gốc", hit["url"])
                        st.caption(f"Nguồn: {hit.get('source_id', '—')} · Trang: {hit.get('page', '—')}")
            else:
                st.caption("Lượt này chưa có nguồn tài liệu truy xuất. Kết quả phân loại/độ nhạy được tính từ checkpoint A03, không phải từ tài liệu web.")
            profile = result.get("profile_snapshot", {})
            if profile:
                with st.expander("Hồ sơ dùng ở lượt này"):
                    st.dataframe(pd.DataFrame([
                        {"Chỉ số": FIELD_LABELS[key], "Bạn cung cấp": str(value) if value is not None else "Chưa có"}
                        for key, value in profile.items()]), hide_index=True)
            if result.get("routing"):
                with st.expander("RL đã chọn hành động nào?", expanded=True):
                    st.dataframe(pd.DataFrame([
                        {"Bước": i+1, "Trạng thái": d["state"], "RL chọn": d["action_label"],
                         "Q đã chọn": round(d["q_selected"], 4)}
                        for i, d in enumerate(result["routing"])]), hide_index=True)
                    st.caption("Q là lợi ích kỳ vọng theo reward mô phỏng workflow, không phải xác suất bệnh. Khi chạy web không thử ngẫu nhiên và không tự học từ hồ sơ.")
                with st.expander("Q-values và điều kiện công cụ"):
                    st.json(result["routing"])
            if result.get("trace"):
                with st.expander("Các bước của agent"):
                    st.json(result["trace"])
        if st.session_state.context.values:
            with st.expander("Hồ sơ hiện tại", expanded=False):
                st.json(st.session_state.context.values)
                if st.button("Cập nhật chỉ số"):
                    process("Đánh giá nguy cơ mắc bệnh của tôi")
                    st.rerun()
# Trang 2: Xem metadata revision, danh sách nguồn và bộ ba quan hệ đang có trong Neo4j.
elif page == "Kho tri thức":
    st.title("Kho tri thức")
    try:
        g = graph()
        st.json({key: value for key, value in g.active().items() if key != "manifest_json"})
        st.dataframe(pd.DataFrame(g.sources()), hide_index=True)
        st.dataframe(pd.DataFrame(g.facts()), hide_index=True)
    except Exception as exc:
        st.error(str(exc))
# Trang 3: Xem metric kiểm thử của model A03, bảng đối chứng A03/A04/A05 và manifest nguồn.
else:
    st.title("Đánh giá mô hình")
    metadata = json.loads((MODELS / "metadata.json").read_text())
    st.write(f"Mô hình đang liên kết: MLP PyTorch A03 · epoch {metadata['best_epoch']}.")
    st.dataframe(pd.DataFrame(metadata["test_metrics"].items(), columns=["Metric test A03", "Giá trị"]), hide_index=True)
    st.caption("Kết quả trong metadata của bộ model đang dùng; xem evaluation/user_model_verification.json để đối chiếu kiểm thử lại.")
    for name in ["a03_comparison.csv", "a04_comparison.csv", "a05_comparison.csv"]:
        with st.expander(name):
            st.dataframe(pd.read_csv(ROOT / "evaluation" / name), hide_index=True)
    st.caption("Các bảng đối chứng bên trên kế thừa lần đóng gói trước, có thể khác lần bạn huấn luyện. Thông tin model đang chạy lấy trực tiếp từ metadata ở đầu trang. Chỉ so trực tiếp khi cùng dữ liệu, split và tác vụ.")
    st.json(json.loads((ROOT / "SOURCE_MANIFEST.json").read_text()))

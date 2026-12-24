# Project liên kết A03 và KG & RAG

Đặt thư mục theo cấu trúc:

```text
Final/
├── A03_Diabetes_50000/
│   ├── risk_support.py
│   ├── models/  # risk_mlp.pt, metadata.json, preprocessor.joblib, preprocessor_state.json
│   ├── data/diabetes_risk.csv
│   └── reports/
├── KG_RAG_Neo4j/
│   ├── .env
│   ├── graph_store.py, embedding.py, retrieval.py, assistant.py, config.py
│   └── ... các file của bài KG & RAG bản chốt
└── project/
    └── Diabetes_MultiAgent/
        ├── app.py, agents.py, runtime.py, predict_worker.py
        ├── preprocessing.py, check_links.py
        ├── Project_Diabetes_MultiAgent.ipynb
        └── ... tài liệu, bảng đánh giá, kiểm thử
```

Project không chứa models/ hoặc kg_rag/. risk_support.RiskMLP, checkpoint và metadata được đọc từ A03; Encoder, Retriever, GraphStore và KnowledgeAssistant được import từ bài KG & RAG. Không train, không fit lại, không tự build/restore KB.

## Ghép bản cập nhật vào các bài đã có

Gói ZIP này là bản ghép, không chứa toàn bộ A03/KG cũ. Giữ nguyên hai thư mục bài gốc. Chép nội dung Final/ trong ZIP vào Final/ đang dùng (merge, không xóa/thay thế cả thư mục bài gốc).

- A03/models/preprocessor_state.json: các thống kê đã fit của A03, xuất từ pipeline gốc và đã đối chiếu. Đây không phải model mới. Dùng JSON tránh nạp joblib sklearn khác phiên bản. Checkpoint/joblib gốc không đổi.
- KG_RAG_Neo4j/assistant.py: bản vá nhận personal_context để Qwen dùng hồ sơ vừa xác nhận. Giữ truy xuất, Qwen, nguồn và kiểm tra citation của bài cũ; không thay database hay embedding. Có thể sao lưu assistant.py cũ trước khi chép.
- project/Diabetes_MultiAgent: code giao diện và các agent mới. Không giữ models/ hoặc kg_rag/ cũ trong thư mục project này.

## Cấu hình và chạy

Mặc định tìm hai bài từ vị trí runtime.py, không phụ thuộc nơi mở Terminal. Nếu tên/đường dẫn khác, tạo .env cạnh app.py:

```dotenv
A03_ROOT=../../A03_Diabetes_50000
KG_RAG_ROOT=../../KG_RAG_Neo4j
```

Có thể dùng đường dẫn tuyệt đối; đường dẫn tương đối luôn tính từ thư mục app.py. Đọc cấu hình Neo4j/Ollama từ .env của bài KG gốc. Nếu project cũng đặt các biến này thì project được ưu tiên. Không chép mật khẩu vào notebook hoặc gửi lên git.

Chạy trong thư mục Final/project/Diabetes_MultiAgent bằng môi trường Python đang dùng:

```bash
python -m pip install -r requirements.txt
python check_links.py
python -m streamlit run app.py
```

check_links.py in đường dẫn nguồn thực, kiểm hash A03 và giao diện nhận hồ sơ của KG; không mở Neo4j, không gọi Ollama, không sửa model. Nếu thiếu thư mục hay import nhầm bài, dừng và báo đường dẫn cần sửa, không tự dùng model dự phòng.

Bật Neo4j Desktop và Ollama để hỏi đáp có nguồn. Giữ database, active revision và model EmbeddingGemma/Qwen hiện có. Không chạy prepare.py hoặc restore chỉ vì đổi giao diện project. kb_tools.py chỉ dành cho thao tác quản trị khi chủ động gọi, và chạy ở KG_RAG_ROOT.

## Chat theo hồ sơ

Khung chat ở trái; nguồn và snapshot hồ sơ của từng câu trả lời ở phải. Gõ “Đánh giá nguy cơ mắc bệnh của tôi” → điền form → kiểm tra đơn vị → xác nhận và gửi. MLP A03 phân loại; RAG tổng hợp kiến thức có nguồn dựa trên hồ sơ đã cung cấp. Hồ sơ mới thay ngữ cảnh hiện tại; Cuộc trò chuyện mới xóa ngữ cảnh. Không tự lưu hồ sơ thật vào Neo4j/CSV.

Hỏi tiếp “Kết quả này nghĩa là gì?”, “HbA1c của tôi có ý nghĩa gì?”, “Chỉ số nào ảnh hưởng nhiều nhất?” hoặc “Chỉ số nào làm tăng nguy cơ cao?”. Độ nhạy đo chênh lệch điểm khi thay từng biến số bằng trung vị train. Lớp High được xét riêng khi hỏi nguy cơ cao. Không phải nguyên nhân gây bệnh hay phần trăm đóng góp; softmax chưa hiệu chỉnh thành xác suất mắc bệnh.

## Notebook và kiểm thử

Notebook trình bày code các agent; model và code KG được nạp từ đường dẫn bài gốc. SHOW_TORCH_ARCHITECTURE/SHOW_KG_CODE chỉ hiển thị source gốc khi demo. RUN_MODEL=True chạy checkpoint thật; RUN_CONNECTED=False để kiểm tra ngoại tuyến, đổi True khi bật Neo4j/Ollama.

```bash
python -m pip install pytest
python -m pytest tests -q
python verify_a03.py
```

Kiểm thử UI dùng MLP thật và mô phỏng phần sinh RAG. Nội dung sinh Qwen live cần kiểm tra trên máy demo. Các bảng đánh giá trong evaluation/ là bằng chứng khóa học và các lần tích hợp trước; evaluation/linked_verification.json ghi riêng lần chuyển sang liên kết. Không suy ra độ đúng lâm sàng từ test dữ liệu tổng hợp.

## Đồng bộ với models.zip bạn gửi

Bản này dùng nguyên checkpoint A03 best epoch **17**, Python nguồn 3.14.6, PyTorch 2.14.0, sklearn 1.9.0. Model không đổi trọng số trong quá trình tích hợp. SHA256 trong SOURCE_MANIFEST.json được đối chiếu lại với risk_mlp.pt, metadata.json và preprocessor.joblib bạn cung cấp, không bỏ kiểm tra hash.

File preprocessor_state.json cũ bạn gửi chứa thống kê khớp pipeline nhưng thông tin source_joblib_sha256/source_sklearn_version vẫn thuộc bản đóng gói trước. Bản sửa xuất lại các thống kê từ chính joblib của bạn, sửa đúng provenance, không fit lại. Đã kiểm tra float32 khớp chính xác trên 50.000 dòng.

Sau khi cập nhật, dùng project mới và thay preprocessor_state.json ở A03/models/ bằng file trong ZIP. **Giữ nguyên risk_mlp.pt, metadata.json và preprocessor.joblib của bạn.** Không chạy huấn luyện lại. assistant.py của KG không đổi so với bản liên kết trước.

Metadata mới: Accuracy 85,7333%, Balanced Accuracy 76,9577%, Macro-F1 0,714137. evaluation/user_model_verification.json ghi kiểm tra lại bộ mới; các log/bảng cũ là lịch sử, không phải kết quả checkpoint epoch 17.

## RL đang điều phối trực tiếp trên web

Supervisor nhận câu hỏi và trạng thái hồ sơ, tạo observation. **RoutingPolicy.choose** đọc Q-table ở policy/routing_q.json, chọn hành động có Q cao nhất trong các hành động đủ điều kiện. Dispatcher thực thi chính hành động được chọn; không dùng nhánh luật khác để thay lựa chọn của RL. Nếu thiếu/hỏng policy thì báo lỗi, không tự hạ về điều phối bằng luật.

Năm hành động: open_form (mở form), lookup (PatientAgent), predict (RiskAgent chạy A03), rag (KG & RAG gốc), explain (đọc kết quả/đo độ nhạy). Một lượt có thể có nhiều bước:

| Yêu cầu/trạng thái | Chuỗi hành động policy đang chọn |
|---|---|
| Hỏi kiến thức | rag |
| Yêu cầu đánh giá nhưng chưa xác nhận dữ liệu | open_form |
| Tra hồ sơ mẫu | lookup |
| Phân loại hồ sơ mẫu | lookup → predict → rag |
| Gửi hồ sơ đã xác nhận | predict → rag |
| Hỏi tiếp kết quả/chỉ số ảnh hưởng | explain → rag |
| Hỏi ảnh hưởng nhưng chưa có kết quả | open_form |

Panel bên phải có **RL đã chọn hành động nào?**, hiện state, action và Q của từng bước; mở chi tiết để xem các hành động đủ điều kiện, bị chặn và SHA256 policy thực tế. Q là lợi ích kỳ vọng theo reward workflow, không phải xác suất bệnh.

### Policy học như thế nào?

Bản này đã huấn luyện **riêng policy điều phối**, không train lại A03. MDP có 11 trạng thái và 5 hành động, gồm các chuyển tiếp nhiều bước. Q-learning dùng alpha=0,15, gamma=0,9, epsilon-greedy khi train, 6.000 episode/seed; chạy 5 seed 42/11/22/33/44. Policy seed 42 được đóng gói sẵn. Reward do thiết kế tác vụ quy định: +2,95 hoàn thành, +0,45 bước đúng còn tiếp, −1,05 sai tác vụ và −5 vi phạm điều kiện. Đây là reward mô phỏng, không phải kết quả điều trị hay đánh giá thật của người dùng.

Khi chạy web chỉ lấy greedy argmax từ Q-table, không exploration và không cập nhật policy từ hồ sơ người dùng. Các ràng buộc vẫn được kiểm tra riêng: không predict dữ liệu chưa xác nhận; không explain khi chưa có kết quả; không lookup khi thiếu ID. Mỗi state vẫn có từ hai hành động đủ điều kiện trở lên; action mask không tự quyết định công cụ thay Q-table. Nhận diện ý định đầu vào vẫn dùng keyword/parser; RL không tự học hiểu ngôn ngữ tự nhiên.

Để xem đánh giá policy có sẵn:

```bash
python qlearning_routing.py
```

Chỉ khi chủ động muốn train lại **policy điều phối mô phỏng**:

```bash
python qlearning_routing.py --train
```

Chạy app bình thường không cần lệnh train. Các file trọng số/model A03 và Neo4j không được sửa bởi hai lệnh này. evaluation/qlearning_training.json ghi 5 seed; evaluation/rl_deployment_verification.json ghi kiểm thử tích hợp. Hoàn thành 11/11 state mô phỏng không chứng minh RL tốt hơn rule hoặc cải thiện chất lượng trả lời y khoa. Chưa học từ phản hồi thật hoặc đo tác động lâm sàng.

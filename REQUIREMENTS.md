# Đối chiếu yêu cầu project

| Yêu cầu | Hiện thực trong gói | Phạm vi kiểm tra |
|---|---|---|
| Dùng các bản chốt | SOURCE_MANIFEST.json ghi SHA256 gói đầu vào, bản A03 MLP do người dùng gửi, checkpoint epoch 17 và assistant.py bản sửa riêng | Đọc metadata và chạy checkpoint A03 thật |
| Phân loại nguy cơ bằng DL | RiskAgent dùng MLP PyTorch A03, 16 trường, thống kê tiền xử lý train A03, ba lớp Low/Moderate/High | Chạy hồ sơ mẫu và đo điểm lớp thật |
| Tiền xử lý tương thích | State JSON xuất từ pipeline A03; không nạp joblib khác phiên bản | Khớp float32 trên 50.000 dòng và ca biên |
| Checkpoint và metric A03 | Trọng số nguyên gốc, không train lại | Chạy lại 7.500 mẫu test, khớp nhãn và score |
| Nhập chỉ số | Form trong chat, số và category, ô chưa có, xác nhận, báo imputation và ngoài train | Kiểm tra render form và logic validation |
| Nhập bằng chat | Nhận field=value có dấu chấm phẩy, điền trước vào form | Kiểm tra parser và bắt buộc xác nhận trước phân loại |
| Tra hồ sơ từ chat | PatientAgent truy vấn Patient_ID trong Neo4j | Lấy hồ sơ số 1 thật trong database thử nghiệm |
| Phối hợp đa agent | Supervisor, Input, Patient, Risk, RAG trao đổi dữ liệu theo workflow và ghi trace | Kiểm tra luồng mock và luồng thật Neo4j + MLP |
| Hỏi tiếp sau kết quả | Trạng thái cuộc hội thoại giữ bộ chỉ số và kết quả gần nhất | Kiểm tra không dùng lại kết quả khi đổi hồ sơ và tách session |
| Giải thích chỉ số ảnh hưởng | Thay từng biến số bằng trung vị train, đo thay đổi điểm lớp ban đầu | Chạy inference theo batch thật; chưa là causal attribution |
| KG & RAG tập trung | Text và embedding trên node Neo4j, truy vấn đúng active revision/domain | Thử restore, đọc node và cả hai cách tìm thật |
| Vector / exact / TF-IDF | Sidebar chọn mode, K và exact; graph mở rộng tối đa 3 đoạn | Truy vấn vector index và exact đã chạy, kiểm tra code nối tham số |
| Qwen và EmbeddingGemma | HTTP Ollama, digest/dimension, prompt tổng hợp kế thừa assistant mới nhất | Chưa chạy hai model Ollama trực tiếp trong phiên kiểm tra project này |
| Nguồn book/web/PDF | Danh mục 29 URL trong KG, gồm 25 diabetes WHO/Vinmec/NIDDK/Endotext/PDF | Nguồn nằm ở bài KG gốc/Neo4j đang active; không tải lại khi chạy project |
| JSON và Cypher | Dùng JSON/Cypher đã có trong thư mục KG gốc; CLI gọi theo KG_RAG_ROOT | Restore JSON thật; Cypher kế thừa bản chốt đã có dữ liệu |
| Demo web có nav | Trò chuyện, Kho tri thức, Đánh giá, danh sách nguồn, trace | Streamlit AppTest kiểm tra trang và form |
| Notebook dễ demo | 17 code cell có giải thích; agent hiện trực tiếp, code model/KG được import và có tùy chọn xem source bài gốc | 17 cell chạy tuần tự qua IPython, inference thật; cell kết nối được kiểm tra qua script tích hợp riêng |
| Rule và RL | Parser/điều kiện bằng luật; Q-learning chọn 5 hành động thực tế trên web qua Q-table | Policy học từ MDP workflow nhiều bước; trace hiển thị state/action/Q; không học y khoa |
| Kết quả A01–A06 | Bảng kết quả có provenance, phân biệt dữ liệu/tác vụ | Kế thừa các báo cáo; chưa đánh giá lại toàn bộ mô hình trên một split chung |

## Những giới hạn cần ghi khi trình bày

- Dataset diabetes tổng hợp, có missing và các hồ sơ không nhất quán. Đầu ra là nhãn nguy cơ theo dataset. Việc xác minh đơn vị và đánh giá lâm sàng chưa hoàn thành.
- Project dùng KB đang active của bài KG gốc. Không có snapshot riêng trong project và không tự build/restore. Chất lượng full/notes phụ thuộc KB bạn đã nạp; các kết quả full và notes là hai corpus khác nhau.
- Policy Q-learning học offline trong mô phỏng và đã được nạp để chọn công cụ trên web. Nhận diện ý định, validation và các điều kiện công cụ vẫn dùng luật. Chưa có bằng chứng RL cải thiện chất lượng RAG hoặc hỗ trợ y khoa so với rule baseline.
- Qwen có thể vẫn diễn giải sai hoặc dùng đoạn sai chủ đề. Mã trích dẫn hợp lệ chưa xác minh được mức hỗ trợ của mọi câu.
- OCR chưa được đưa vào project này vì chưa được chốt thành yêu cầu. A06 xử lý vàng/Tesla, chưa có chuỗi thời gian tiểu đường tương ứng để tích hợp thành dự báo sức khỏe.

## Bản liên kết thư mục

Model được đọc từ ../../A03_Diabetes_50000 và code KG được import từ ../../KG_RAG_Neo4j. Không có models/ hoặc kg_rag/ trong project. check_links.py kiểm tra đường dẫn và SHA256 mà không kết nối dịch vụ. Chỉ bổ sung state JSON của A03 và giao diện nhận ngữ cảnh trong assistant.py của KG; không train hay dựng KB mới.

## Đồng bộ models.zip người dùng

Bộ model epoch 17 được xác minh lại SHA256 checkpoint/metadata/joblib; JSON tiền xử lý xuất lại từ bộ của người dùng, không fit. Đã so tiền xử lý trên 50.000 dòng và chạy checkpoint trên 7.500 dòng test, metric khớp metadata. Chỉ file state JSON và cấu hình project thay đổi; không ghi đè trọng số của người dùng. Xem evaluation/user_model_verification.json.

## Cập nhật RL điều phối

RoutingPolicy được gọi trong vòng dispatch Supervisor; thay Q-values có thể thay hành động thực thi (đã kiểm thử), không chỉ đổi nhãn hiển thị. Ràng buộc xác nhận đầu vào độc lập với policy. Không cập nhật Q trực tuyến và không thay trọng số A03/KB.

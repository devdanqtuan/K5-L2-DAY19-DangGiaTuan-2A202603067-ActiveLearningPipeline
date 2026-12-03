# Báo cáo Day 19 · Active learning

## 1. Dữ liệu

- **Weight khởi tạo**: `yolo26n.pt` (giữ nguyên cấu hình giữa các vòng: 50 epoch, `imgsz=640`, `batch=8`, `freeze=23`, `AdamW`, `lr0=0.001`, `seed=19`).
- **Số ảnh test và số box theo từng lớp** (`car`, `truck`, `pedestrian`): 30 ảnh test (`R04`, `R05`, `R06`), tổng cộng 94 box gồm `car`: 79, `truck`: 4, `pedestrian`: 11.
- **Cách tôi chọn 20 ảnh vòng 0 và lý do**: Dùng `tools/al.py init` để lấy 20 ảnh từ `data/pool/images/` trải đều qua toàn bộ 7 đoạn ghi của tập pool (`R01`: 3, `R02`: 3, `R03`: 3, `R07`: 3, `R08`: 3, `R09`: 3, `R10`: 2) và đảm bảo hai ảnh cùng đoạn ghi cách nhau tối thiểu 3 giây. Cách chọn này giúp tập train ban đầu (52 box: 41 `car`, 5 `truck`, 6 `pedestrian`) đa dạng về bối cảnh đường phố, ánh sáng và góc nhìn thay vì dồn vào một đoạn video ngắn.
- **Quy ước tôi tự thêm khi gán nhãn**: Áp dụng nhất quán theo `docs/GUIDELINE.md` cho các ca biên:
  - Rơ-moóc khung lưới đen che khuất hoàn toàn xe kéo (ví dụ `d19_025.jpg`, `d19_051.jpg`, `d19_167.jpg`, `d19_286.jpg`, `d19_119.jpg`, `d19_279.jpg`) và rơ-moóc sàn kéo theo xe đầu kéo (`d19_085.jpg`, `d19_153.jpg`) đều **không gán**; chỉ gán phần đầu kéo `truck` khi nhận diện được.
  - Khi vật bị cột đèn, thân cây hoặc người đi bộ chia đôi nhưng vẫn cùng một xe (`d19_085.jpg` ở SUV xám `368..444`, `d19_288.jpg` ở xe tải thùng trắng `69..125`), gán **một box** bao phần nhìn thấy.
  - Bỏ qua vệt lóa/phản chiếu nắng trên kính lái (ví dụ góc phải dưới ở `d19_133.jpg`, `d19_245.jpg`), xe buýt (`d19_093.jpg`), người đang đạp xe và các xe ở xa cao dưới 16 px (`d19_057.jpg` duyệt với 0 box).

## 2. Kết quả từng phase

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.565 | 0.765 | 0.798 | 0.781 | 0.859 | 0.178 | 0.657 |
| round0 | 20 | 0.682 | 0.815 | 0.798 | 0.806 | 0.892 | 0.650 | 0.503 |
| round1 | 35 | 0.668 | 0.802 | 0.862 | 0.831 | 0.920 | 0.524 | 0.561 |
| round2 | 50 | 0.731 | 0.788 | 0.872 | 0.828 | 0.925 | 0.688 | 0.582 |

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test.

## 3. Từng vòng active learning

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 53 / 6 / 1 / 16 / 7 | `d19_085.jpg` (uncertainty `0.9341`, 12 box ở conf ≥ 0,05): giao lộ đông xe ở xa chồng lấn người đi bộ và đầu kéo; model tạo box trùng trên xe bên trái và tách đôi một SUV bị người đi bộ chắn giữa. `d19_093.jpg` (`0.8056`): model phân vân giữa xe buýt với `truck` và vẽ 2 box chồng lên cùng một xe ở mép trái. |
| round2 | 15 / 15 | 35 / 1 / 1 / 6 / 6 | `d19_210.jpg` (uncertainty `0.8252`) và `d19_133.jpg` (`0.7184`): ảnh ngược sáng, có bóng cây che khuất xe đỗ và vệt lóa kính lái; ở `d19_133.jpg` model chỉ đóng khung phần gầm xe tải thùng trắng và gán nhầm thành `car`. `d19_057.jpg` (`0.5000`, 0 box): đường vắng, chỉ có xe ở rất xa < 16 px. |

## 4. Phân tích

- **So sánh model sau train với baseline COCO**:
  - `mAP50` tăng từ `0.565` (baseline) lên `0.682` (round0), dao động nhẹ xuống `0.668` ở round1 nhưng **Recall** tăng mạnh (`0.798 → 0.862`), và đạt **`0.731`** ở round2 (`+0.166` so với baseline, Recall đạt `0.872`, F1 đạt `0.828`).
  - Theo từng lớp ở `round2` so với `baseline`: `car` tăng từ `0.859 → 0.925` (`+0.066`, Recall `0.835 → 0.937`), `truck` tăng mạnh từ `0.178 → 0.688` (`+0.510`), trong khi `pedestrian` giảm từ `0.657 → 0.582` (`-0.075`, dù đã hồi phục dần từ `0.503` ở round0 lên `0.561` ở round1 và `0.582` ở round2).
- **Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao?**
  - **Cải thiện nhiều nhất:** `truck` (`AP50: 0.178 → 0.688`). Lý do: trên COCO pretrained, nhiều xe tải nhỏ/thùng kín hoặc góc nhìn xéo bị lẫn sang `car`/`bus` hoặc dự đoán thừa (baseline có tới `fp = 12` cho `truck`, precision chỉ `0.200`). Sau 2 vòng AL bổ sung các ca xe tải thùng khó (`d19_025`, `d19_085`, `d19_086`, `d19_129`, `d19_133`, `d19_245`), AP50 tăng rõ rệt.
  - **Kém nhất:** `pedestrian` (`AP50: 0.657 → 0.582`, `Recall = 0.455`, chỉ phát hiện `5/11` GT ở conf ≥ 0,25). Lý do: tổng số mẫu `pedestrian` trong tập train rất ít (chỉ 6 box ở round0, 5 box ở round1, và 0 box ở round2 do các ảnh bất định vòng 2 chủ yếu rơi vào ca xe cộ ngược sáng/khuất), đồng thời `freeze=23` với chỉ vài chục ảnh làm đầu phát hiện khó cân bằng lớp thiểu số so với lớp `car` chiếm đa số (141 box sau 3 vòng).
- **Lỗi theo ID ảnh (trên kết quả `round2`)**:
  - **Bỏ sót (FN):** Trong `d19_253.jpg`, người đi bộ đứng trong nhóm sát nhau ở vỉa hè (`GT: pedestrian` tại `(259.0, 147.0, 267.0, 174.0)`) bị model bỏ sót (trong khi người đứng ngay cạnh `(264.0, 149.0, 271.0, 177.0)` được phát hiện với `conf = 0.7014`). **Giả thuyết:** hai người đứng rất gần và chồng lấn một phần khiến đặc trưng bị che khuất và bị NMS triệt tiêu box kề nhau, cộng thêm dữ liệu train thiếu các cụm nhiều người đi bộ.
  - **Nhận nhầm (FP):** Trong `d19_253.jpg`, model dự đoán nhầm một người đang **đạp xe đạp** ở mép phải thành `pedestrian` với `conf = 0.6415` tại `(439.5, 122.8, 466.2, 183.5)` (theo guideline người đi xe đạp không được gán). **Giả thuyết:** backbone/đầu phân loại kế thừa từ COCO vốn xếp mọi người (kể cả người đi xe đạp) vào lớp `person`, còn tập train 50 ảnh chưa có đủ mẫu phản ví dụ người đi xe đạp để model học loại trừ. *(Ngoài ra, trong `d19_084.jpg`, xe buýt shuttle trắng ở mép trái bị nhận nhầm thành `truck` với `conf = 0.3927` tại `(2.6, 55.5, 114.3, 220.0)` do hình dáng thân hộp dài giống xe tải.)*
- **Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0?**
  - 20 ảnh vòng 0 được rải đều theo đoạn ghi nên chứa nhiều khung đường thoáng, mật độ xe trung bình và ánh sáng tương đối thuận lợi.
  - Ngược lại, ảnh model chọn ở vòng 1 và vòng 2 tập trung vào các tình huống biên có độ bất định cao: giao lộ đông xe chồng lấn (`d19_085`, `d19_153`), xe bị che bởi cây/xe khác/rơ-moóc (`d19_025`, `d19_210`, `d19_288`), xe buýt gây nhầm với `truck` (`d19_093`), bóng râm đậm/ngược sáng/lóa kính (`d19_129`, `d19_133`, `d19_245`) và ảnh trống không có vật ≥ 16 px (`d19_057`).

## 5. Giới hạn

- **Giới hạn của bộ test 30 ảnh từ ba đoạn ghi:** Số lượng mẫu cho lớp thiểu số rất nhỏ (`truck`: 4 box, `pedestrian`: 11 box), nên chỉ cần thay đổi 1 box TP/FP ở `truck` hay `pedestrian` đã làm AP50 và mAP50 dao động mạnh (như `AP50 truck` tụt từ `0.650` xuống `0.524` ở round1 rồi tăng lại `0.688` ở round2). Ba đoạn ghi (`R04`, `R05`, `R06`) cũng chưa đại diện hết toàn bộ điều kiện thời tiết, góc quay và mật độ giao thông thực tế.
- **Vòng dừng và hướng làm tiếp nếu có thêm hai giờ:** Tôi dừng ở **round2** (50 ảnh train) vì đã hoàn thành đủ 2 vòng active learning bắt buộc, `mAP50` đạt `0.731` và đã có sẵn danh sách gợi ý cho `round3`. Nếu có thêm hai giờ, tôi sẽ: (1) thực hiện tiếp **round3** và bổ sung thêm ảnh pool có **người đi bộ**, **người đi xe đạp** (hard negative) và **xe buýt** để kéo `AP50 pedestrian` và giảm FP `truck`; (2) rà soát lại sự nhất quán của nhãn vòng 0 (như ca rơ-moóc lưới đen ở `d19_007.jpg` trước khi có quy ước chặt ở vòng sau); (3) thử huấn luyện một thí nghiệm riêng với số epoch cao hơn hoặc unfreeze thêm layer (giữ tách biệt khỏi vòng so sánh chuẩn) sau khi đủ dữ liệu hơn.

```Hệ thống chatbot tư vấn thông tin

Mô tả:
Nhận văn bản do người dùng gõ vào để trò chuyện
Hệ thống nhận dạng văn bản, phân loại câu trò chuyện, tìm câu trả lời để giao tiếp với người dùng
Nội dung tư vấn nên hạn chế trong một lĩnh vực hẹp (tư vấn chọn ngành, chọn trường...), sau đó mới phát triển dần lên.

Các công việc cần thực hiện:
Thu thập/xây dựng mẫu cho máy học
Tìm hiểu các thuật toán/ đánh giá và lựa chọn thuật toán phù hợp cho bài toán
Xây dựng hệ thống nhận dạng trên server web
Xây dựng hệ thống client (điện thoại/web/desktop) kết nối vào server để chạy




- Những bài có phần sai giống nhau một phần hoặc toàn bộ, những bài có nội dung không liên quan đến đề tài /đề bài của mình, bài làm có một phần hoặc toàn bộ nội dung tham khảo từ các công cụ AI thì bị kết luận là COPY và đều bị 0đ. Không phân biệt ai là thủ phạm, ai là nạn nhân. Thậm chí 2 bài không copy nhau nhưng cùng tham khảo từ một nguồn, mà nguồn đó bị sai thì cũng bị coi là copy của nhau nhé.
- Khi bị kết luận copy thì bị trừ thêm 1đ chuyên cần như trong mục điểm CC đã quy định.
```
```
BT01 - Đánh giá lựa chọn thuật toán

1. Trình bày về bài toán đề tài của nhóm và các bài toán con liên quan (1-2 trang)

2. Xây dựng dữ liệu (đối với các đề tài dùng học máy):
- Nhóm thu thập dữ liệu và gán nhãn mẫu theo chiến lược đã được hướng dẫn
- Lưu ý đảm bảo đủ về số lượng và mức độ phong phú của ngữ cảnh, điều kiện khi thu thập mẫu
- Có thể thu thập từ các nguồn trên mạng rồi về tự gán nhãn phù hợp với bài toán của mình. Ví dụ: ảnh xe phi phạm giao thông (cho bài nhận dạng xe vi phạm), nhận xét của người dùng về sản phẩm (review sản phẩm), video về bạo lực học đường....
- Trình bày các số liệu thống kê liên quan đến bộ dữ liệu vừa xây dựng/ tìm được.
- Nếu không tự xây dựng được bộ dữ liệu của mình thì có thể dùng lại các bộ dữ liệu có sẵn (điểm sẽ thấp hơn)
Tất cả trình bày chi tiết vào 1 chương của báo cáo (bao gồm cả phần giới thiệu bài toán).

3. Đánh giá và lựa chọn thuật toán:
- Lựa chọn 3-5 thuật toán liên quan đề tài mình, lưu ý chọn thuật toán có sẵn thư viện, nổi tiếng hay phổ biến hay hiệu quả cao được chứng minh trong thực tế rồi.
- Mỗi thuật toán giới thiệu trong 1/2-1 trang (giới thiệu đặc trưng, ưu nhược điểm)
- Trình bày kịch bản và phương pháp đánh giá phù hợp (chọn 1 trong các phương pháp đã học)
- Trình bày quá trình đánh giá, minh chứng (chụp ảnh màn hình kết quả chạy model/thuật toán/chơi game) 
- Tổng hợp, so sánh, phân tích kết quả thu được để lựa chọn thuật toán phù hợp nhất.
 Trình bày các nội dung này trong chương số 2.

Kết quả bài này nộp 2 chương báo cáo trên. Điểm tính chung cả nhóm.
Mỗi nhóm chỉ cần cử một bạn nộp bài. Nếu nhóm nào có nhiều bạn nộp, sẽ tính bài nộp cuối cùng.
Bạn nào không tham gia thực hiện, ghi rõ ngoài bìa chỗ danh sách thành viên nhóm, là không làm. Yêu cầu bìa đọc kỹ trong thông báo chung.

```


# Model Evaluation Methods

## 1. Hold-out Validation (Đánh giá ngẫu nhiên)

* **Input**: Dataset of *N samples*, *k classes*, and an algorithm to evaluate.
* **Steps**:

  1. Split dataset into:

     * Training set: 70%
     * Test set: 30%
  2. Train algorithm on training set → Model **M**.
  3. Test model **M** on test set and observe results.
* **Metrics**:

  * Accuracy
  * Precision
  * Recall
  * F1-Score

---

## 2. Cross-Validation (Đánh giá chéo, k-Fold Validation)

* **Steps**:

  1. Split dataset into *k* equal folds (commonly k=10).
  2. Repeat k times:

     * Use fold *k* as test set.
     * Use remaining folds as training set.
     * Train → Evaluate → Collect metrics.
  3. Compute the average of all metrics across k iterations.
* **Benefit**: More reliable estimation compared to a single hold-out split.

---

## 3. Mean Square Error (MSE)

* Used for regression tasks.

* **Formula**:

  $$
  MSE = \frac{1}{n}\sum_{i=1}^n (y_i - \hat{y_i})^2
  $$

* **Interpretation**:

  * Smaller **MSE** → Better model.

---

# Multi-class Evaluation

## 1. One-vs-All (OVA)

* Treat each class as **positive** vs all others as **negative**.
* For each class:

  * Train/test and compute **Accuracy, Precision, Recall, F1**.
* **Final metric**: Average across all classes (weighted or unweighted).

---

## 2. Multi-label Classification

* Each sample can belong to multiple classes.
* **Notation**:

  * $A$: true labels of a sample
  * $B$: predicted labels
  * $C = A \cap B$: correct predictions
* **Per-sample metrics**:

  * Precision = $|C| / |A|$
  * Recall = $|C| / |B|$
* **Average metrics** across all samples:

  $$
  Precision = \frac{1}{n} \sum_{i=1}^n Precision_i
  $$

  $$
  Recall = \frac{1}{n} \sum_{i=1}^n Recall_i
  $$
* **F1-Score**:

  $$
  F1 = \frac{2 \cdot Precision \cdot Recall}{Precision + Recall}
  $$





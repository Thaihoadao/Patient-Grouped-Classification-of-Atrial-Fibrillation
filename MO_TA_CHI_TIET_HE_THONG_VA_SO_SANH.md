# Mô tả chi tiết hệ thống và so sánh với các nghiên cứu khác

Tài liệu này đi kèm [báo cáo toàn diện](BAO_CAO_TOAN_DIEN_DU_AN_PPG.md). Phần đầu mô tả từng khối xử lý và chỉ ra file code tương ứng. Phần sau đặt kết quả cạnh các bài đã công bố trên cùng dữ liệu.

## 1. Sơ đồ chung

![Fig. 1](figures/fig1_methods.png)

| Bước | Việc làm | Code |
|---|---|---|
| 1 | Đọc bản ghi, nội suy tuyến tính mẫu bị thiếu | `MIMIC-III/pipeline/data_loader.py` |
| 2 | Cắt đoạn 30 giây, lọc 0,5–8 Hz, khử xu hướng | `pipeline/preprocessing.py` |
| 3 | Dò đỉnh tâm thu, tính 20 đặc trưng gốc | `pipeline/feature_extraction.py` |
| 4 | Bộ PPG-9, ECG-4, chỉ số chất lượng | `pipeline/refined_features.py`, `pipeline/beats.py` |
| 5 | 26 đặc trưng thứ tự nhịp | `pipeline/rhythm_study.py` |
| 6 | LR, RF, SVM, GB | `pipeline/machine_learning.py` |
| 7 | CNN | `pipeline/cnn.py` |
| 8 | Kiểm định, khoảng tin cậy | `pipeline/evaluation.py`, `pipeline/full_metrics.py` |
| 9 | Bệnh viện thứ hai, huấn luyện chung | `pipeline/external_validation.py` |
| 10 | Bản C cho vi điều khiển | `MIMIC-III/embedded/` |

Mọi thông số (tần số lọc, ngưỡng dò đỉnh, số fold) nằm ở `MIMIC-III/pipeline/config.py`.

## 2. Từng khối

### 2.1. Lọc và dò đỉnh

- Butterworth thông dải, bậc thiết kế 4, 0,5–8,0 Hz, chạy xuôi rồi chạy ngược để không lệch pha. Dải này chứa nhịp mạch từ 30 lần/phút.
- Đỉnh tâm thu (bộ gốc): cực đại cục bộ có độ nhô từ 0,15 SD. Nếu hai đỉnh cách nhau dưới 0,30 giây thì giữ đỉnh cao hơn.
- Đỉnh tâm thu (PPG-9 và Sequence-26): MSPTDfast trong NeuroKit2, không dùng ngưỡng biên độ.
- PPG và ECG ghi cùng lúc. Để so hai bên, mỗi xung PPG được ghép một-một với đỉnh R trong khoảng ±150 ms, sau khi trừ một độ trễ cố định của từng bản ghi.

### 2.2. Bộ 20 đặc trưng gốc (PPG-20)

| Nhóm | Đặc trưng | Cách tính |
|---|---|---|
| Biên độ | mean, SD, RMS | Trên đoạn đã lọc. Sau khi khử xu hướng, mean bằng 0 và RMS trùng SD. |
| Thời gian | số đỉnh, mean và SD của PP interval | Từ đỉnh tâm thu |
| Độ phức tạp | sample entropy | m = 2, r = 0,20 SD |
| Tự hồi quy (AR) | 4 hệ số | Phương trình Yule–Walker bậc 4 |
| Hilbert | mean và SD của đường bao, mean của sin và cos pha, mean và SD của tần số tức thời | Tín hiệu giải tích của biến đổi Hilbert |
| Phổ | tần số đỉnh, tổng công suất, spectral entropy | Welch, cửa sổ Hann 1.024 mẫu, chồng 50% |

### 2.3. Bộ PPG-9

PP interval (mean, CV, RMSSD/mean, turning point ratio), spectral entropy và tần số đỉnh trong 0,5–8 Hz, sample entropy, CV của đường bao, SD của tần số tức thời. Bộ này không phụ thuộc biên độ, nhờ vậy không bị ảnh hưởng bởi thang đo khác nhau giữa các bản ghi. Nó được chọn sau khi đã thấy lỗi của bộ gốc.

### 2.4. Bộ 26 đặc trưng thứ tự nhịp (Sequence-26)

Gọi q là khoảng nhịp chia cho trung vị của đoạn.

| Nhóm | Đặc trưng |
|---|---|
| Cơ bản (4) | mean, CV, RMSSD/mean, turning point ratio |
| Phân bố (8) | trung vị của \|q − 1\|, tỷ lệ hiệu liên tiếp trên 50 ms, độ lệch, độ nhọn, entropy của histogram, q nhỏ nhất, q lớn nhất, tỷ lệ \|q − 1\| < 0,08 |
| Poincaré (3) | SD1/mean, SD2/mean, SD1/SD2 |
| Thứ tự (4) | tự tương quan trễ 1, 2, 3; sample entropy của q (m = 1, ngưỡng 0,06) |
| Nhịp sớm (4) | tỷ lệ nhịp ngắn (q < 0,85), nhịp dài (q > 1,15), nhịp ngắn có nhịp dài theo sau, CV sau khi bỏ các cặp này |
| Mẫu lặp (3) | phần phương sai còn lại sau khi trừ mẫu lặp 2, 3, 4 nhịp |

Ý tưởng: rung nhĩ không có quy luật, còn ngoại tâm thu là một nhịp ngắn thường kèm một khoảng nghỉ.

### 2.5. Mô hình

| Mô hình | Thiết lập |
|---|---|
| LR | Chuẩn hóa đặc trưng, phạt L2, C = 1 |
| RF | 300 cây, √p đặc trưng mỗi lần chia, mỗi lá ít nhất 2 đoạn |
| SVM | Nhân RBF, C = 1, γ = 1/p |
| GB | 100 cây, tốc độ học 0,1, tối đa 31 lá, mỗi lá ít nhất 20 đoạn |
| CNN | 5 khối tích chập (16, 32, 64, 64, 64 kênh, độ dài 7), batch norm, ReLU, max pooling 2, lấy trung bình theo thời gian, dropout 0,5; đầu vào 750 mẫu ở 25 Hz; 75.921 tham số; AdamW, 20 vòng, batch 64 |

Ngoài ra có hai phương pháp đã công bố được viết lại để đối chứng: COSEn (sample entropy của khoảng nhịp với m = 1, dung sai bắt đầu từ 30 ms và nới đến khi có ít nhất 5 cặp khớp, cộng ln 2r, trừ ln của khoảng nhịp trung bình) và hồi quy logistic trên RMSSD chuẩn hóa, Shannon entropy (16 ô), turning point ratio. Mã nguồn: `MIMIC-III/pipeline/published_detectors.py`.

Mọi mô hình đều cân bằng trọng số lớp. Thiết lập được chốt trước lần chạy đầu tiên.

### 2.6. Hiệu chuẩn xác suất

Hiệu chuẩn tại chỗ: p' = 1 / (1 + exp(−(a + b·logit(p)))), với a và b ước lượng bằng hợp lý cực đại trên k bệnh nhân của bệnh viện mới, mỗi bệnh nhân có trọng số như nhau. Mã nguồn: `MIMIC-III/pipeline/calibration.py`. Kết quả ở mục 10 của [KET_QUA_PHAN_LOAI.md](KET_QUA_PHAN_LOAI.md).

### 2.7. Cổng chất lượng

Chỉ số là tương quan trung bình giữa từng xung và xung trung bình của đoạn. Đoạn dưới 0,86 bị xếp là "không đọc được", không phải "không rung nhĩ". Ngưỡng lấy từ bài đã công bố, không chỉnh theo dữ liệu.

### 2.8. Bản C cho vi điều khiển

Viết bằng số thực đơn (single precision), không dùng heap. Chip mục tiêu là STM32F405: Cortex-M4F 168 MHz, 1 MB flash, 128 KB RAM. Chương trình chạy trong giả lập QEMU. Số chu kỳ ước tính từ số lệnh đã chạy và bảng thời gian lệnh của ARM.

| Mô hình | Flash (KB) | RAM (KB) | Triệu chu kỳ | Thời gian (ms) | Phần của 30 giây |
| --- | ---: | ---: | ---: | ---: | ---: |
| LR | 52 | 77 | 139,9 | 833 | 2,8% |
| RF | 273 | 77 | 140,0 | 833 | 2,8% |
| GB | 99 | 77 | 140,0 | 833 | 2,8% |
| SVM | 75 | 77 | 140,1 | 834 | 2,8% |
| CNN | 302 | 76 | 48,3 | 288 | 1,0% |

Thời gian từng bước của bản Random Forest:

| Bước | Triệu chu kỳ | Thời gian (ms) |
| --- | ---: | ---: |
| Lọc và khử xu hướng | 1,58 | 9,4 |
| Biên độ | 1,27 | 7,5 |
| Đỉnh và PP interval | 0,47 | 2,8 |
| Sample entropy | 125,25 | 745,5 |
| AR | 3,79 | 22,6 |
| Hilbert | 5,96 | 35,5 |
| Phổ Welch | 1,63 | 9,7 |
| Random Forest | 0,04 | 0,2 |

## 3. So sánh với các nghiên cứu trên cùng dữ liệu

Các số của nghiên cứu khác là số do chính tác giả công bố. Bảng không xếp hạng, vì cách chia dữ liệu và tỷ lệ đoạn bị loại rất khác nhau.

### 3.1. MIMIC PERform AF (35 người)

| Nghiên cứu | Phương pháp | Cách đánh giá | Đoạn bị loại | Kết quả |
|---|---|---|---|---|
| **Đề tài này, bộ gốc** | 20 đặc trưng; LR, RF, SVM, GB; 30 giây | 5-fold, tách bệnh nhân | Không | AUC 0,892–0,933, accuracy 0,859–0,876 |
| **Đề tài này, có cổng chất lượng** | Như trên | Như trên | 10,1% | AUC 0,963–0,986, accuracy 0,909–0,939 |
| Davies và cộng sự [1] | Transformer huấn luyện trước; 10 giây | Leave-one-subject-out | Không nêu | AUC 0,93 (0,96 khi bỏ hai người tín hiệu kém) |
| Das và cộng sự [2] | Mạng sâu Bayes | Học trên bộ khác, thử ở đây | 0% / 22,4% | AUC 0,911 / 0,931 |
| Zhang và Yuan [3] | Transformer autoencoder; 10 giây | Học trên bộ khác, thử ở đây | Không nêu | AUC 0,904–0,910; accuracy 0,866–0,884 |
| Yalcin và Latoschik [4] | Mạng hồi quy trên ECG; 30 giây | 19 người học, 9 người thử | Không nêu | Accuracy 0,951 |
| Lee và cộng sự [5]* | Thiết bị đeo PPG/ECG | Không nêu trong tóm tắt | Không nêu | Accuracy 0,952 |
| Choi [6] | Transformer; 30 giây | 3-fold theo người | Khoảng 20% | Accuracy 0,981 |
| Pedrosa-Rodriguez và cộng sự [7] | Mô hình xếp chồng trên đặc trưng CNN; 15 giây | Chia 70/30, không nói rõ theo người hay theo đoạn | Cửa sổ thiếu mẫu | Accuracy 0,977; AUC 0,997 |
| Singh và cộng sự [8] | 22 đặc trưng PPG và ECG; 80 giây | Chia 80/20 theo đoạn, không nhắc đến tách người | 44/525 | Accuracy 0,979 |
| Pachori và cộng sự [9] | Variational mode decomposition | 10-fold, ghi là độc lập theo người | Không nêu | Accuracy 0,991 |
| Hasan và Hao [10] | Chỉ số thời gian – tần số; một đoạn 80 giây mỗi người | 32 người, không có tập thử riêng | 3 người | Accuracy 1,00 |

### 3.2. Fuwai, phần công khai (91 người)

Tác giả bộ dữ liệu đã bỏ các đoạn nhiễu (19,4% của bộ đầy đủ) trước khi công bố. Mọi nghiên cứu dưới đây dùng phần đã bỏ nhiễu này.

| Nghiên cứu | Phương pháp | Cách đánh giá | Kết quả |
|---|---|---|---|
| **Đề tài này** | Sequence-26; LR, RF, SVM, GB; 10 giây | Học trên MIMIC, thử ở đây | AF với các nhịp khác: AUC 0,92–0,93 |
| **Đề tài này, CNN** | CNN trên dạng sóng; 10 giây | 5-fold, tách bệnh nhân | AF với các nhịp khác: AUC 0,975 |
| Liu và cộng sự [11] | CNN; 10 giây | 45 người thử, 137 người học | AF: recall 0,944, specificity 0,934. Sáu nhịp: accuracy 0,850 |
| Vargova và cộng sự [12] | RF, 12 đặc trưng | Chia theo người (63/14/14) | Ba lớp: accuracy 0,88 |
| Gelen và cộng sự [13] | Đặc trưng mẫu; kNN, SVM | 10-fold, không nói rõ đơn vị chia | Sáu nhịp: accuracy 0,913 |
| Wu và cộng sự [14] | Mạng phần dư và hồi quy | Trộn đoạn, 60/20/20 | Sáu nhịp: accuracy 0,924 |
| Li và cộng sự [15] | Mạng tích chập và hồi quy | 60/20/20 theo đoạn, không nhắc đến người | Sáu nhịp: accuracy 0,887 |
| Botvidsson và cộng sự [16]* | CNN | 10-fold và tập độc lập, tóm tắt không nêu đơn vị chia | Ba lớp: balanced accuracy 0,895 và 0,828 |

So trực tiếp trên cùng 45 người kiểm tra của Liu và cộng sự:

| Mô hình | Số người học | Recall (AF) | Specificity | Precision | F1 | Accuracy sáu nhịp |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Liu và cộng sự, CNN | 137 | 0,944 | 0,934 | 0,891 | – | 0,850 |
| Đề tài này, CNN sáu đầu ra | 46 | 0,952 | 0,925 | 0,879 | 0,914 | 0,842 |
| Đề tài này, CNN hai lớp | 46 | 0,966 | 0,913 | 0,863 | 0,912 | – |
| Đề tài này, GB với Sequence-26 | 46 | 0,962 | 0,843 | 0,777 | 0,860 | – |
| Đề tài này, CNN + GB | 46 | 0,976 | 0,901 | 0,849 | 0,908 | – |

### 3.3. VitalDB arrhythmia database

| Nghiên cứu | Phương pháp | Cách đánh giá | Kết quả |
|---|---|---|---|
| **Đề tài này** | Sequence-26, GB, khoảng RR; 10 giây | 5-fold, tách bệnh nhân | AF với các nhịp khác: AUC 0,987 |
| Oh và cộng sự [17] | Nhiều mô hình phối hợp; PPG, 12 nhịp | Tách bệnh nhân, 65 người thử | Bảy lớp: F1 của AF 0,75, macro F1 0,425 |
| Lee và cộng sự [18] | Mạng huấn luyện trước; PPG, 10 giây | 5-fold, tách bệnh nhân, 413 người | Bốn lớp: macro AUC 0,917 |

\* Chỉ đọc được tóm tắt.

### 3.4. Đọc bảng thế nào

- Trên MIMIC, bộ gốc của đề tài ngang với các bài tách theo người hoặc dùng MIMIC làm tập thử ngoài (AUC 0,90–0,93).
- Khi cố tình trộn đoạn của cùng một người, các mô hình của đề tài cũng đạt accuracy 96–99%. Vì vậy một con số 97–99% chỉ có nghĩa khi biết rõ đơn vị chia và tỷ lệ đoạn bị loại.
- Trên cùng 45 người của Liu và cộng sự, mô hình của đề tài gần ngang bài gốc dù học trên số người bằng khoảng một phần ba.

## 4. Tài liệu tham khảo của bảng so sánh

1. H. J. Davies và cộng sự. Interpretable pre-trained transformers for heart time-series data. *arXiv*, 2024. <https://arxiv.org/abs/2407.20775>
2. S. S. S. Das và cộng sự. BayesBeat: Reliable atrial fibrillation detection from noisy photoplethysmography data. *Proc. ACM Interact. Mob. Wearable Ubiquitous Technol.*, 2022. <https://doi.org/10.1145/3517247>
3. L. Zhang và L. Yuan. A multitask Transformer-VAE framework for robust PPG denoising and atrial fibrillation screening. *BMC Med. Imaging*, 2026. <https://doi.org/10.1186/s12880-026-02399-9>
4. M. Yalcin và M. E. Latoschik. End-to-end non-invasive ECG signal generation from PPG signal: A self-supervised learning approach. *Front. Physiol.*, 2026. <https://doi.org/10.3389/fphys.2026.1694995>
5. Y. Lee và cộng sự. Cooperative PPG/ECG wearable system for atrial fibrillation diagnosis. *IEEE Sensors J.*, 2025. <https://doi.org/10.1109/JSEN.2025.3526245>
6. K. Choi. TinyML-based photoplethysmography (PPG) analysis for atrial fibrillation detection. *Sensors*, 2026. <https://doi.org/10.3390/s26227229>
7. A. Pedrosa-Rodriguez và cộng sự. Leveraging IoT devices for atrial fibrillation detection: A comprehensive study of AI techniques. *Appl. Sci.*, 2024. <https://doi.org/10.3390/app14198945>
8. A. Singh và cộng sự. Atrial fibrillation detection using machine learning. *arXiv*, 2026. <https://arxiv.org/abs/2602.18036>
9. D. Pachori và cộng sự. Detection of atrial fibrillation from PPG sensor data using variational mode decomposition. *IEEE Sensors Lett.*, 2024. <https://doi.org/10.1109/LSENS.2024.3358589>
10. M. Hasan và Z. Hao. Atrial fibrillation detection from at-rest PPG signals using an SDOF-TF method. *Sensors*, 2026. <https://doi.org/10.3390/s26020416>
11. Z. Liu và cộng sự. Multiclass arrhythmia detection and classification from photoplethysmography signals using a deep convolutional neural network. *J. Am. Heart Assoc.*, 2022. <https://doi.org/10.1161/JAHA.121.023555>
12. E. Vargova và cộng sự. Going beyond atrial fibrillation in arrhythmia classification from photoplethysmography signals. *Proc. Comput. Cardiol. (CinC)*, 2024. <https://doi.org/10.22489/CinC.2024.110>
13. M. A. Gelen và cộng sự. TQCPat: Tree quantum circuit pattern-based feature engineering model for automated arrhythmia detection using PPG signals. *J. Med. Syst.*, 2025. <https://doi.org/10.1007/s10916-025-02169-0>
14. Y. Wu và cộng sự. Res-BiANet: A hybrid deep learning model for arrhythmia detection based on PPG signal. *Electronics*, 2024. <https://doi.org/10.3390/electronics13030665>
15. S. Li và cộng sự. Multi-class arrhythmia detection from PPG signals based on VGG-BiLSTM hybrid deep learning model. *Biosensors*, 2026. <https://doi.org/10.3390/bios16050235>
16. J. Botvidsson và cộng sự. Cardiac arrhythmia detection leveraging deep learning convolutional neural network. *Proc. 47th Annu. Int. Conf. IEEE Eng. Med. Biol. Soc. (EMBC)*, 2025. <https://doi.org/10.1109/EMBC58623.2025.11253367>
17. S. Oh và cộng sự. Cardiologent: Multi-agent clinical decision support for patient-level arrhythmia assessment, urgency, and management. *arXiv*, 2026. <https://arxiv.org/abs/2607.25340>
18. C.-H. Lee và cộng sự. A cardiorespiratory foundation model pretrained on ten physiological signals for perioperative and critical care. *arXiv*, 2026. <https://arxiv.org/abs/2611.15004>

Danh mục đầy đủ nằm trong `paper_ieee/refs.bib`.

# Báo cáo toàn diện: phát hiện rung nhĩ từ tín hiệu PPG

Tác giả: Hoang Anh Nguyen, Xuan Bach Dinh, Anh Vu Tran (tác giả liên hệ), Trường Điện – Điện tử, Đại học Bách khoa Hà Nội.
Ngày 1/1/2027. Bản tiếng Việt của bài báo *Data Splitting, Signal Quality, and Premature Beats in PPG-Based Detection of Atrial Fibrillation*. Bài chưa qua phản biện.

Bài báo: [PDF](paper/Patient-Grouped_AF_PPG_ECG_MIMIC_PERform_preprint.pdf), [phụ lục](paper/supplement.pdf), [nguồn LaTeX](paper_ieee/). Bản hội thảo 4 trang nội dung + 1 trang tài liệu tham khảo cho IEEE EMBC 2027: [PDF](paper/EMBC2027_conference_paper.pdf), [nguồn LaTeX](paper_embc/). Các bảng số đầy đủ: [KET_QUA_PHAN_LOAI.md](KET_QUA_PHAN_LOAI.md). Chi tiết kỹ thuật và so sánh với các nghiên cứu khác: [MO_TA_CHI_TIET_HE_THONG_VA_SO_SANH.md](MO_TA_CHI_TIET_HE_THONG_VA_SO_SANH.md).

## 1. Tóm tắt

- Đề tài phát hiện rung nhĩ (AF) từ tín hiệu PPG đo ở đầu ngón tay. Dữ liệu PPG gồm 126 bệnh nhân của hai bệnh viện. Nhịp tim của 473 người trong VitalDB được dùng thêm để học quy luật nhịp.
- Mọi kết quả chính đều tính trên bệnh nhân mà mô hình chưa từng thấy.
- Mô hình tốt nhất (trung bình của CNN và gradient boosting) đạt AUC 0,971, recall 0,920, specificity 0,912, precision 0,865 trên 126 người.
- Trộn đoạn của cùng một người vào cả tập huấn luyện và tập kiểm tra làm AUC tăng giả 0,066–0,104 với bốn mô hình dùng đặc trưng và 0,295 với CNN.
- Ngoại tâm thu dễ bị nhầm thành AF. Thêm 26 đặc trưng về thứ tự các nhịp đưa AUC giữa AF và ngoại tâm thu từ 0,71–0,72 lên 0,84–0,88.
- Hai phương pháp đã công bố (COSEn; RMSSD + entropy + TPR), chạy trên cùng dữ liệu, đạt 0,74–0,81 ở cùng phép thử đó.
- Trong 126 người, tỷ lệ đoạn ngoại tâm thu bị gọi nhầm là AF giảm từ 44% (RF với PPG-9) xuống 20% (CNN + GB).
- Xác suất của mô hình học ở một bệnh viện bị cao quá khi mang sang bệnh viện khác. Hiệu chuẩn bằng khoảng 20 bệnh nhân tại chỗ giảm được sai số này.
- Bản C với Random Forest cần 273 KB flash, 77 KB RAM và khoảng 0,83 giây cho mỗi đoạn 30 giây trên STM32F405 giả lập.

## 2. Câu hỏi nghiên cứu

1. Cách chia dữ liệu làm kết quả thay đổi bao nhiêu?
2. Mô hình học ở một bệnh viện có dùng được ở bệnh viện khác không?
3. Các nhịp bất thường khác, nhất là ngoại tâm thu, có bị nhầm thành AF không, và sửa thế nào?
4. Khoảng cách giữa các xung PPG khác khoảng RR của ECG ra sao khi có rung nhĩ?
5. Xác suất mà mô hình đưa ra có đúng không, và một bệnh viện mới cần bao nhiêu bệnh nhân để hiệu chuẩn lại?
6. Toàn bộ chuỗi xử lý có chạy vừa trên một vi điều khiển thông dụng không?

## 3. Dữ liệu

| Bộ dữ liệu | Bệnh nhân | Tín hiệu | Đoạn | Nhãn |
|---|---|---|---|---|
| MIMIC PERform AF | 35 (19 AF, 16 non-AF) | PPG và ECG ghi cùng lúc, 125 Hz, 20 phút mỗi người | 1.400 đoạn 30 giây (760 AF, 640 non-AF) | AF, nhịp xoang |
| Fuwai, phần công khai (Liu và cộng sự) | 91 | PPG, 100 Hz, đã lọc sẵn | 46.827 đoạn 10 giây (tác giả đã bỏ đoạn nhiễu, 19,4% của bộ đầy đủ) | 6 loại nhịp: xoang, PAC, PVC, SVT, VT, AF |
| VitalDB arrhythmia | 473 | Chỉ dùng thời điểm nhịp và nhãn nhịp, không có PPG | 46.112 cửa sổ 10 giây | 10 loại nhịp |

Dữ liệu gốc không nằm trong kho này. README ghi chỗ tải từng bộ. Phần công khai của Fuwai không ghi giấy phép, nên ở đây chỉ có bảng tổng hợp và ba đoạn ví dụ trong Fig. 5.

## 4. Phương pháp

![Fig. 1](figures/fig1_methods.png)

*Fig. 1. Các bước xử lý, cấu trúc CNN và hai cách chia dữ liệu.*

**Tiền xử lý.** Mỗi đoạn PPG được lọc thông dải Butterworth 0,5–8 Hz theo hai chiều để không lệch pha, rồi khử xu hướng tuyến tính.

![Fig. S7](figures/figS7_preprocessing.png)

*Fig. S7. Từng bước trên tín hiệu PPG. ECG ở hàng đầu chỉ dùng để đối chiếu.*

**Dò đỉnh và thuật ngữ.** Đỉnh tâm thu là cực đại cục bộ có độ nhô ít nhất 0,15 SD, cách nhau ít nhất 0,30 giây. Bộ đặc trưng cải tiến dùng thuật toán MSPTDfast. Khoảng giữa hai đỉnh PPG gọi là PP interval, độ biến thiên của nó là PRV. RR interval và HRV chỉ dùng cho ECG. Không có đỉnh R nào được dùng để tìm xung PPG.

**Đặc trưng.**

| Bộ | Nội dung |
|---|---|
| PPG-20 (gốc) | Biên độ (3), thời gian (3), sample entropy (1), hệ số AR bậc 4 (4), Hilbert (6), phổ (3) |
| PPG-9 | 9 đặc trưng không phụ thuộc biên độ |
| Sequence-26 | 26 đặc trưng mô tả thứ tự các khoảng PP hoặc RR |
| ECG-4 | 4 đặc trưng khoảng RR từ ECG, chỉ để tham chiếu |

**Mô hình.** Logistic Regression (LR), Random Forest (RF), SVM, gradient boosting (GB) và một CNN một chiều 75.921 tham số.

**Phương pháp đã công bố để đối chứng.** COSEn (Lake và Moorman 2011) và bộ ba RMSSD, Shannon entropy, turning point ratio (Dash và cộng sự 2009) được viết lại và chạy trên cùng bệnh nhân, cùng cách chia. Cả hai vốn làm cho khoảng RR của ECG.

**Hiệu chuẩn.** Độ dốc hiệu chuẩn (lý tưởng bằng 1), tỷ số số đoạn AF dự đoán trên số đoạn AF thật, Brier, ECE, và độ nhạy khi giữ độ đặc hiệu 90% và 95%. Để mô phỏng một bệnh viện mới, xác suất của mô hình học trên MIMIC được chỉnh bằng hồi quy logistic hai tham số trên k bệnh nhân của Fuwai (k từ 3 đến 40), rồi thử trên những người còn lại, lặp 100 lần.

**Kiểm định.** 5-fold, mọi đoạn của một bệnh nhân luôn nằm trong cùng một fold. Trong 7 người của mỗi fold MIMIC có 3 hoặc 4 người AF. Việc chia được lặp lại 50 lần (CNN 10 lần). Có thêm leave-one-patient-out và nested cross-validation. Khoảng tin cậy 95% tính bằng bootstrap theo bệnh nhân, 2.000 lần.

## 5. Kết quả

### 5.1. PPG so với ECG khi rung nhĩ

Tính trên 33 người có xung PPG dùng được, giá trị là trung vị:

| Đại lượng | Non-AF (14 người) | AF (19 người) |
|---|---|---|
| Đỉnh R không có xung PPG | 0,9% | 7,8% |
| SD của hiệu PP − RR | 14 ms | 22 ms |

Khi rung nhĩ, nhiều nhịp đến sớm bơm ít máu nên xung quá yếu để thấy được. Hai khoảng RR khi đó gộp thành một khoảng PP dài. Vì vậy nhịp mạch thấp hơn nhịp tim, còn PRV cao hơn HRV.

![Fig. S5](figures/figS5_prv.png)

*Fig. S5. Khoảng PP của PPG so với khoảng RR của ECG.*

### 5.2. Phân loại trên MIMIC, tách theo bệnh nhân

| Đặc trưng | Mô hình | AUC trung vị | AUC [KTC 95%] | Recall | Specificity | Precision | F1 | Accuracy |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PPG-20 | LR | 0,906 | 0,920 [0,803; 0,992] | 0,929 | 0,848 | 0,879 | 0,903 | 0,892 |
| PPG-20 | RF | 0,892 | 0,924 [0,827; 0,988] | 0,936 | 0,830 | 0,867 | 0,900 | 0,887 |
| PPG-20 | SVM | 0,933 | 0,950 [0,889; 0,988] | 0,925 | 0,778 | 0,832 | 0,876 | 0,858 |
| PPG-20 | GB | 0,916 | 0,946 [0,875; 0,991] | 0,946 | 0,833 | 0,870 | 0,907 | 0,894 |
| PPG-9 | LR | 0,964 | 0,965 [0,918; 0,994] | 0,942 | 0,864 | 0,892 | 0,916 | 0,906 |
| PPG-9 | RF | 0,967 | 0,978 [0,948; 0,995] | 0,962 | 0,841 | 0,878 | 0,918 | 0,906 |
| PPG-9 | SVM | 0,979 | 0,984 [0,961; 0,996] | 0,971 | 0,881 | 0,907 | 0,938 | 0,930 |
| PPG-9 | GB | 0,971 | 0,983 [0,958; 0,996] | 0,970 | 0,856 | 0,889 | 0,928 | 0,918 |
| Dạng sóng | CNN | 0,703 | 0,732 [0,566; 0,875] | 0,925 | 0,373 | 0,637 | 0,754 | 0,673 |

*Phép chia chính, 1.400 đoạn 30 giây, ngưỡng 0,5. Cột AUC trung vị lấy trên 50 lần chia (CNN 10 lần).*

![Fig. 2](figures/fig2_roc.png)

*Fig. 2. Đường ROC và ma trận nhầm lẫn.*

CNN có recall cao nhưng specificity rất thấp, vì nó gọi phần lớn người không rung nhĩ là AF. Bốn mô hình còn lại không khác nhau rõ rệt.

### 5.3. Trộn đoạn làm kết quả đẹp giả

| Mô hình | MIMIC, tách người | MIMIC, trộn đoạn | Chênh lệch [KTC 95%] | Fuwai, tách người | Fuwai, trộn đoạn | Chênh lệch [KTC 95%] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| LR | 0,907 | 0,990 | +0,083 [+0,009; +0,205] | 0,880 | 0,892 | +0,012 [+0,008; +0,016] |
| RF | 0,893 | 0,998 | +0,104 [+0,025; +0,217] | 0,926 | 0,957 | +0,030 [+0,020; +0,044] |
| SVM | 0,932 | 0,997 | +0,066 [+0,019; +0,133] | 0,926 | 0,948 | +0,023 [+0,015; +0,031] |
| GB | 0,916 | 0,998 | +0,082 [+0,011; +0,185] | 0,930 | 0,959 | +0,029 [+0,020; +0,040] |
| CNN | 0,705 | 0,999 | +0,295 [+0,156; +0,448] | 0,975 | 0,989 | +0,014 [+0,008; +0,021] |

*AUC trung bình. "Trộn đoạn" nghĩa là đoạn của cùng một người nằm ở cả hai tập. Kết quả đó không dùng để báo cáo hiệu năng.*

### 5.4. Hai bản ghi hỏng và cổng chất lượng

Hai người không rung nhĩ (p062160 và p087675) có PPG gần như không còn xung. Họ gây ra 53–78% số báo động giả. Một chỉ số chất lượng tín hiệu với ngưỡng 0,86 đã công bố loại được cả hai mà không cần ECG hay nhãn. Specificity tăng từ 0,778–0,848 lên 0,886–0,966, đổi lại 10,1% số đoạn bị xếp là "không đọc được".

![Fig. 4](figures/fig4_failures.png)

*Fig. 4. ECG và PPG của bốn người bị sai nhiều nhất.*

### 5.5. Thử ở bệnh viện thứ hai

Mô hình chỉ học trên 35 người của MIMIC, đem thử trên 91 người của Fuwai:

| Đặc trưng và dữ liệu học | Nhịp xoang | PAC, PVC | SVT, VT | Tất cả nhịp khác |
| --- | ---: | ---: | ---: | ---: |
| PPG-9, học từ PPG của MIMIC | 0,99–1,00 | 0,71–0,72 | 0,81–0,92 | 0,87–0,90 |
| Sequence-26, học từ PPG của MIMIC | 0,99–1,00 | 0,84–0,88 | 0,85–0,89 | 0,92–0,93 |
| Sequence-26, học từ RR của VitalDB | 0,99 | 0,87 | 0,87–0,90 | 0,93–0,94 |

*AUC của AF so với từng nhóm nhịp.*

Mô hình tách rất tốt AF khỏi nhịp xoang, nhưng kém với ngoại tâm thu vì PAC và PVC cũng làm khoảng PP thay đổi nhiều như AF. Đặc trưng thứ tự nhịp giảm rõ lỗi này nhưng chưa hết. Khi chỉ học từ khoảng RR của VitalDB, tức là không có PPG nào, mô hình vẫn đạt AUC 0,87 với ngoại tâm thu.

![Fig. 6](figures/fig6_sequence.png)

*Fig. 6. Vai trò của thứ tự các nhịp.*

**So với phương pháp đã công bố, chạy trên cùng dữ liệu**

| Dữ liệu học | Phương pháp | Nhịp xoang | PAC, PVC | SVT, VT | Tất cả nhịp khác |
| --- | --- | ---: | ---: | ---: | ---: |
| MIMIC | COSEn | 0,986 [0,976; 0,993] | 0,741 [0,696; 0,783] | 0,899 [0,865; 0,929] | 0,898 [0,875; 0,919] |
| MIMIC | RMSSD, entropy, TPR | 0,972 [0,955; 0,985] | 0,798 [0,752; 0,839] | 0,863 [0,814; 0,911] | 0,898 [0,870; 0,921] |
| VitalDB (RR) | COSEn | 0,986 [0,976; 0,993] | 0,743 [0,699; 0,784] | 0,899 [0,864; 0,928] | 0,898 [0,875; 0,919] |
| VitalDB (RR) | RMSSD, entropy, TPR | 0,967 [0,947; 0,981] | 0,811 [0,764; 0,850] | 0,872 [0,825; 0,917] | 0,901 [0,873; 0,924] |
| MIMIC và Fuwai | COSEn | 0,955 [0,914; 0,985] | 0,741 [0,699; 0,783] | 0,896 [0,849; 0,932] | 0,897 [0,867; 0,923] |
| MIMIC và Fuwai | RMSSD, entropy, TPR | 0,947 [0,911; 0,973] | 0,800 [0,757; 0,839] | 0,862 [0,792; 0,916] | 0,898 [0,870; 0,923] |

*AUC [KTC 95%] trên 91 người Fuwai, trừ hai dòng cuối là 126 người. Với cùng dữ liệu học, cả bốn mô hình Sequence-26 đều hơn hai phương pháp này ở phép thử với PAC, PVC, và mọi khoảng tin cậy của chênh lệch đều nằm trên 0.*

### 5.6. Huấn luyện chung trên 126 người

| Đặc trưng | Mô hình | AUC [KTC 95%] | Recall | Specificity | Precision | F1 | Accuracy |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| PPG-20 | RF | 0,927 [0,906; 0,944] | 0,831 | 0,854 | 0,778 | 0,804 | 0,845 |
| PPG-9 | RF | 0,928 [0,910; 0,944] | 0,858 | 0,847 | 0,775 | 0,814 | 0,851 |
| Sequence-26 | RF | 0,952 [0,936; 0,967] | 0,878 | 0,894 | 0,836 | 0,857 | 0,888 |
| PPG-9 + Sequence-26 | RF | 0,956 [0,941; 0,968] | 0,877 | 0,897 | 0,839 | 0,858 | 0,889 |
| Dạng sóng | CNN | 0,962 [0,946; 0,974] | 0,896 | 0,902 | 0,849 | 0,872 | 0,899 |
| Sequence-26 và dạng sóng | CNN + GB | 0,971 [0,959; 0,981] | 0,920 | 0,912 | 0,865 | 0,892 | 0,915 |

*Đoạn 10 giây, 5-fold tách theo bệnh nhân, trung bình 10 lần chia.*

**Báo động giả vì ngoại tâm thu**

| Mô hình | Recall (AF) | PAC và PVC [KTC 95%] | PAC | PVC | SVT, VT | Nhịp xoang |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RF, PPG-9 | 85,8 | 44,3 [38,0; 51,0] | 51,9 | 38,8 | 15,4 | 4,6 |
| COSEn | 88,9 | 40,3 [32,7; 47,4] | 47,9 | 34,8 | 16,4 | 5,4 |
| RMSSD, entropy, TPR | 87,8 | 41,1 [35,4; 46,7] | 44,3 | 38,8 | 24,2 | 8,7 |
| RF, Sequence-26 | 87,8 | 27,9 [22,0; 34,2] | 37,0 | 21,3 | 11,4 | 4,0 |
| GB, Sequence-26 | 90,1 | 32,9 [26,7; 39,2] | 40,9 | 27,0 | 13,5 | 4,6 |
| CNN, dạng sóng | 89,6 | 17,0 [12,5; 21,9] | 24,3 | 11,7 | 6,5 | 8,4 |
| CNN + GB | 92,0 | 19,7 [14,5; 25,8] | 29,3 | 12,7 | 8,1 | 5,1 |

*Tỷ lệ đoạn bị gọi là AF ở ngưỡng 0,5, tính theo %. Trung bình 10 lần chia, 126 người.*

### 5.7. Cùng 45 người kiểm tra với Liu và cộng sự

| Mô hình | Số người học | Recall (AF) | Specificity | Precision | F1 | Accuracy sáu nhịp |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Liu và cộng sự, CNN | 137 | 0,944 | 0,934 | 0,891 | – | 0,850 |
| Đề tài này, CNN sáu đầu ra | 46 | 0,952 | 0,925 | 0,879 | 0,914 | 0,842 |
| Đề tài này, CNN hai lớp | 46 | 0,966 | 0,913 | 0,863 | 0,912 | – |
| Đề tài này, GB với Sequence-26 | 46 | 0,962 | 0,843 | 0,777 | 0,860 | – |
| Đề tài này, CNN + GB | 46 | 0,976 | 0,901 | 0,849 | 0,908 | – |

*Dòng đầu là số Liu và cộng sự đã công bố. Nhóm này chỉ công khai tập validation và test, nên mô hình của đề tài học trên 46 người, còn họ học trên 137 người.*

### 5.8. Đặc trưng AR và Hilbert

Bỏ nhóm AR, AUC thay đổi từ −0,006 đến +0,005. Bỏ nhóm Hilbert, AUC thay đổi từ −0,028 đến +0,003. Bỏ nhóm phổ, AUC thay đổi từ −0,212 đến −0,125. Trong Random Forest, sáu đặc trưng Hilbert chiếm 23% mức quan trọng và bốn hệ số AR chiếm 2%. Khi xáo trộn từng đặc trưng này trên bệnh nhân mới, AUC giảm nhiều nhất 0,004. Hai nhóm này đóng góp ít.

![Fig. S8](figures/figS8_importance.png)

*Fig. S8. Mức quan trọng của từng đặc trưng trong Random Forest.*

### 5.9. Hiệu chuẩn xác suất

| Phép thử | Đặc trưng | Mô hình | Độ dốc [KTC 95%] | Dự đoán/thật | Brier | ECE | Sens. 90% | Sens. 95% |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Học chung | PPG-9 | RF | 0,90 [0,79; 1,05] | 1,02 | 0,103 | 0,013 | 0,75 | 0,55 |
| Học chung | Sequence-26 | RF | 0,96 [0,83; 1,15] | 1,01 | 0,082 | 0,010 | 0,87 | 0,71 |
| Học chung | Sequence-26 | GB | 0,83 [0,73; 0,96] | 1,07 | 0,086 | 0,034 | 0,86 | 0,69 |
| Học chung | Dạng sóng | CNN | 0,59 [0,52; 0,69] | 1,05 | 0,077 | 0,045 | 0,90 | 0,78 |
| Học chung | Sequence-26 và dạng sóng | CNN + GB | 1,10 [0,96; 1,32] | 1,06 | 0,065 | 0,024 | 0,93 | 0,85 |
| MIMIC → Fuwai | PPG-9 | RF | 0,55 [0,47; 0,64] | 1,40 | 0,155 | 0,139 | 0,57 | 0,32 |
| MIMIC → Fuwai | Sequence-26 | RF | 0,59 [0,48; 0,74] | 1,22 | 0,110 | 0,081 | 0,80 | 0,57 |
| MIMIC → Fuwai | Sequence-26 | GB | 0,38 [0,32; 0,45] | 1,25 | 0,128 | 0,113 | 0,74 | 0,39 |
| MIMIC → Fuwai | Dạng sóng | CNN | 0,25 [0,19; 0,31] | 1,81 | 0,286 | 0,287 | 0,23 | 0,11 |

*"Học chung": 126 người của hai bệnh viện, tách bệnh nhân. "MIMIC → Fuwai": học trên MIMIC, thử trên 91 người Fuwai. Độ dốc nhỏ hơn 1 nghĩa là xác suất quá cực đoan. "Dự đoán/thật" lớn hơn 1 nghĩa là mô hình đoán quá nhiều AF.*

Sau khi học chung hai bệnh viện, Random Forest có xác suất khá đúng. CNN quá tự tin. Mang mô hình học trên MIMIC sang Fuwai thì xác suất bị cao quá, kể cả với Sequence-26 là bộ có AUC tốt ở đó.

| Mô hình | Chưa chỉnh | 3 người | 5 người | 10 người | 20 người | 40 người |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RF, PPG-9 | 0,140 | 0,116 [0,040; 0,293] | 0,079 [0,039; 0,208] | 0,070 [0,033; 0,172] | 0,059 [0,036; 0,134] | 0,055 [0,035; 0,108] |
| LR, Sequence-26 | 0,062 | 0,094 [0,033; 0,255] | 0,065 [0,024; 0,172] | 0,055 [0,020; 0,125] | 0,040 [0,016; 0,095] | 0,037 [0,015; 0,075] |
| RF, Sequence-26 | 0,083 | 0,105 [0,030; 0,257] | 0,075 [0,029; 0,195] | 0,064 [0,028; 0,151] | 0,050 [0,027; 0,102] | 0,048 [0,029; 0,085] |
| GB, Sequence-26 | 0,114 | 0,106 [0,038; 0,261] | 0,081 [0,030; 0,193] | 0,065 [0,027; 0,162] | 0,050 [0,026; 0,110] | 0,044 [0,026; 0,088] |
| CNN | 0,289 | 0,155 [0,071; 0,340] | 0,117 [0,065; 0,301] | 0,100 [0,061; 0,213] | 0,079 [0,057; 0,172] | 0,083 [0,054; 0,141] |

*ECE trung vị trên những người còn lại, trong ngoặc là phân vị 5% và 95% của 100 lần chọn ngẫu nhiên.*

Với 3 người, kết quả tùy vào việc chọn trúng ai. Với khoảng 20 người thì ổn định. Hiệu chuẩn không làm AUC thay đổi. Nó chỉ sửa xác suất và dời điểm cân bằng giữa độ nhạy và độ đặc hiệu. Với CNN học trên MIMIC, vốn có AUC thấp ở Fuwai, recall sau khi chỉnh chỉ còn 53%. Muốn dùng CNN ở nơi mới thì phải học lại với dữ liệu nơi đó.

![Fig. S9](figures/figS9_calibration.png)

*Fig. S9. Hiệu chuẩn trước và sau khi chỉnh.*

### 5.10. Chạy trên vi điều khiển

| Mô hình | Flash (KB) | RAM (KB) | Triệu chu kỳ | Thời gian (ms) | Phần của 30 giây |
| --- | ---: | ---: | ---: | ---: | ---: |
| LR | 52 | 77 | 139,9 | 833 | 2,8% |
| RF | 273 | 77 | 140,0 | 833 | 2,8% |
| GB | 99 | 77 | 140,0 | 833 | 2,8% |
| SVM | 75 | 77 | 140,1 | 834 | 2,8% |
| CNN | 302 | 76 | 48,3 | 288 | 1,0% |

*STM32F405 (Cortex-M4F, 168 MHz), giả lập, cho một đoạn 30 giây.*

Sample entropy của dạng sóng chiếm 89% thời gian. Bản C và bản Python cho cùng kết quả ở 1.398–1.400 trên 1.400 đoạn, tùy mô hình.

## 6. Hạn chế

- Mới có 126 người có PPG, và chỉ 35 người có tín hiệu gốc kèm ECG.
- PPG đo ở đầu ngón tay của người nằm viện. Kết quả không áp dụng cho đồng hồ đeo tay.
- MIMIC và phần công khai của Fuwai không ghi tuổi, giới, màu da của từng người, nên chưa kiểm tra được mô hình có công bằng giữa các nhóm hay không.
- Ngoại tâm thu vẫn bị nhầm: khoảng một phần năm số đoạn PAC, PVC bị gọi là AF ở mô hình tốt nhất.
- VitalDB mới có nhịp tim, chưa có sóng PPG. Nhãn AF của bộ này gộp cả cuồng nhĩ.
- PPG-9, cổng chất lượng, GB, CNN và đặc trưng thứ tự nhịp được thêm sau khi đã biết kết quả ban đầu, nên là kết quả thăm dò.
- Chưa rõ nguyên nhân chính làm CNN kém trên MIMIC.
- Thời gian chạy là ước tính trên giả lập. Chưa đo trên mạch thật và chưa đo điện năng.

## 7. Việc tiếp theo

1. Thêm sóng PPG của VitalDB để có bệnh viện thứ ba.
2. Chạy bản C trên mạch STM32F4 thật, đo thời gian và dòng điện.
3. Thay cách tính sample entropy bằng thuật toán nhanh hơn, hoặc bỏ đặc trưng này.

## 8. Chạy lại từ đầu

```bash
cd MIMIC-III
pip install -r requirements.txt
python main.py                      # tất cả, khoảng 6 giờ trên 2 nhân CPU
python main.py --stages evaluation  # chỉ một bước
```

README có bảng ghi mỗi bảng và mỗi hình của bài do bước nào tạo ra.

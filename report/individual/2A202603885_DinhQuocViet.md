# Báo cáo Day 26 · VLA có người giám sát · Nhánh Robot

- Họ tên: Đinh Quốc Việt
- MSSV: 2A202603885
- Repo: https://github.com/KemmVSAI/K5-L3-DAY26-DinhQuocViet-2A202603885-VLMVLA-ROBOT

Lấy số đo từ `src/robot/results.json` và `src/robot/results/*.csv`. Mọi kết quả là mô phỏng (2D numpy và MuJoCo Panda). Khi so sánh, ghi rõ **metric** (tới đích/5, va chạm/5, takeover/lần, `min_clearance`) và **điều kiện** (τ, biên, thiết kế guard, `handback`, đích có dời không, split tuning/eval).

## 0. Dự đoán so với kết quả

| TN | Dự đoán (chép từ `results.json`) | Kết quả đo | Đúng / sai | Vì sao |
|---|---|---|---|---|
| A | Mình đoán khi hạ tau từ inf xuống 0.05–0.01, số takeover mỗi lượt tăng lên (từ gần 0 lên 1–2 lần) nhưng số va chạm giảm vì các chunk drift/spike bị dừng lại sớm; tới đích giữ nguyên hoặc giảm nhẹ vì expert an toàn hơn. | Seed tuning, guard bật (margin 0.025): hạ τ từ ∞ → 0.01 đưa takeover/lần từ 0.2 lên 1.2 và lỗi lọt (`faults_run_mean`) từ 0.4 về 0.0, nhưng tới đích giữ 4/5 và va chạm vẫn 1 ở mọi τ. | Đúng một nửa | Đúng về takeover tăng và lỗi lọt về 0 (cổng τ chặn được drift/spike mà guard không thấy vì chúng hợp lệ về hình học). Sai về va chạm: va chạm còn lại không do lỗi policy mà do `perceived` sai số cảm biến (bán kính cột bị under-estimate tới 65 %), nên cả expert lẫn policy đều đi sát cột thật ở cùng một seed — hạ τ không chữa được dữ liệu cảm biến sai. |
| B | Tăng biên guard từ 0 lên 0.08 sẽ giảm số va chạm (chunk sát vật cản bị từ chối sớm, quét đoạn bắt được lỗi giữa waypoint) nhưng takeover tăng vì guard từ chối thêm chunk hợp lệ; tới đích gần như không đổi. | Seed tuning, τ = ∞: tăng margin từ 0 → 0.05 đưa va chạm từ 1 về 0 và tới đích từ 4/5 lên 5/5, takeover/lần tăng 0.2 → 1.0; margin 0.08: 0 va chạm nhưng takeover 1.8. | Đúng | Va chạm giảm đúng cơ chế đoán: guard quét cả đoạn (swept) nên bắt được đường cắt qua đĩa giữa hai waypoint mà kiểm waypoint đơn thuần bỏ sót; margin bù thêm sai số bán kính của perception. Đánh đổi đúng hướng: mỗi margin lớn hơn thì từ chối sớm hơn nên takeover/lần tăng gần tuyến tính (0.2 → 1.0 → 1.8). |
| C | Guard thân tay (hand_r 0.05) giảm va chạm với cột so với guard điểm vì khoảng hở thật = bán kính cột + bán kính tay, điểm guard đo sai số ~5cm của detector; body_guard_tau sẽ tốt nhất. | Seed tuning: `no_guard` 0/5 nhấc khối (2 va chạm, 8.4 lỗi lọt); `point_guard` 1/5 (1 va chạm); `body_guard` 1/5 (0 va chạm nhưng 2.6 lỗi lọt); `body_guard_tau` 5/5, 0 va chạm, 0 lỗi lọt. Chọn `body_guard_tau`, eval 5/5 nhấc được khối, 0 va chạm. | Đúng | `body_guard_tau` thắng vì τ bắt lỗi drift/spike (làm tay lệch khỏi quỹ đạo an toàn) mà guard hình học không thấy được trước khi chạy; guard thân riêng lẻ không có τ nên chunk drift hợp lệ hình học vẫn chạy rồi làm rơi khối (1/5). |
| E | Khi đích di chuyển trong lần takeover đầu, replan sẽ tới đích nhiều hơn resume (resume đưa policy về mục tiêu cũ → thêm takeover, có thể timeout); ở đối chứng không di chuyển, replan chỉ tốn thêm HOLD_STEPS bước. | Seed eval (τ 0.02, margin 0.05, expert): `replan` đích dời 5/5 tới đích, 21.2 bước; `resume` đích dời 4/5, 1 timeout, 78.4 bước, 2.0 lỗi/lượt. Đối chứng `replan` không dời: 5/5, 19.2 bước. | Đúng | `resume` giữ belief đích cũ nên policy dùng kế hoạch lỗi thời (`prev`) tới đích đã dời 0.15 → guard/τ từ chối thêm, policy mất nhiều chu kỳ để tiến về đích mới (78.4 bước so với 21.2), lọt 2.0 lỗi/lượt và 1 seed timeout. Cái giá của replan khi không có gì đổi chỉ là HOLD_STEPS = 2 bước chờ (19.2 so với 21.2 bước gần bằng nhau). |

## 1. Độ bất định và biên guard (TN A, B)

Seed tuning. Mỗi ô: tới đích / va chạm (trên 5), takeover/lần.

| τ | ∞ (tắt) | 0,05 | 0,02 | 0,01 |
|---|---|---|---|---|
| TN A | 4/5 · 1 va chạm · tk 0,2 | 4/5 · 1 · tk 0,4 | 4/5 · 1 · tk 0,4 | 4/5 · 1 · tk 1,2 |

| Biên (m) | 0 | 0,025 | 0,05 | 0,08 |
|---|---|---|---|---|
| TN B | 4/5 · 1 va chạm · tk 0,2 | 4/5 · 1 · tk 0,2 | 5/5 · 0 · tk 1,0 | 5/5 · 0 · tk 1,8 |

- τ được chọn: ∞ (cổng τ tắt, vì `experiments.choose` xếp cao nhất theo tới đích → ít va chạm → ít takeover). Trên 5 seed eval (τ = ∞, guard margin 0.025): tới đích 4/5, va chạm 1/5, takeover/lần 0,6, `min_clearance` nhỏ nhất 0,002 m.
- Biên được chọn: 0,05. Trên 5 seed eval (τ = ∞, margin 0.05): tới đích 5/5, va chạm 0/5, takeover/lần 1,6.
- Đánh đổi va chạm ↔ takeover (metric: va chạm/5 và takeover/lần, seed tuning, τ = ∞): margin 0 → 1 va chạm với 0,2 takeover; margin 0.05 → 0 va chạm với 1,0 takeover; margin 0.08 → 0 va chạm với 1,8 takeover. Tức mỗi bước giảm rủi ro phải trả bằng ~0,8–1,0 takeover/lần thêm; vượt 0.05 không đổi va chạm nữa (0.08 cũng 0) mà chỉ tăng gần gấp đôi chi phí người vận hành.
- Vì sao guard một mình (TN B) khác guard + τ (TN A): hai cổng bắt hai **loại lỗi khác nhau**. Guard chỉ thấy lỗi *hình học hợp đồng* — quá tốc độ, ra ngoài workspace, quét đoạn cắt vật cản, quan sát stale — với chunk đã đề xuất; nó mù trước lỗi drift/spike khi chunk vẫn "hợp lệ về hình học" (TN A cho thấy ở τ = ∞ lỗi lọt là 0,4/lượt). Cổng τ chỉ thấy lỗi *bất đồng K mẫu* (drift, spike của `toy_vla`) — nó mù trước lỗi `confident` (K mẫu cùng sai) và trước va chạm do cảm biến sai số, thứ guard bắt được (margin 0.05 đưa va chạm 1 → 0 còn τ trong TN A không). Vì thế thiết lập an toàn là guard + τ cùng bật; trong seed này `choose` chọn τ = ∞ vì với 5 seed tuning của tôi guard một mình đã đủ 4/5→5/5 và chọn ít takeover hơn.

## 2. Tay Panda (TN C)

Seed tuning. Mỗi ô: tới đích / va chạm (trên 5), takeover/lần.

| Thiết kế | `no_guard` | `point_guard` | `body_guard` | `body_guard_tau` |
|---|---|---|---|---|
| Kết quả | 0/5 nhấc · 2 va chạm · tk 0,0 | 1/5 · 1 va chạm · tk 12,6 | 1/5 · 0 va chạm · tk 14,2 | 5/5 · 0 va chạm · tk 15,4 |

- Thiết kế được chọn và số eval: `body_guard_tau` (τ 0.02, guard bật, hand_r 0.05). Trên 5 seed eval: 5/5 nhấc được khối, 0 va chạm, 0 timeout, takeover/lần 11,6 (5,2 do τ + 6,4 do guard), `min_clearance` nhỏ nhất 0,081 m.
- Vì sao guard điểm thua guard thân: tay máy có **thân**, TCP chỉ là một điểm. Detector ngưỡng màu ước lượng đĩa đỉnh cột rồi kiểm trong mặt phẳng bàn; nếu chỉ kiểm điểm TCP (hand_r = 0) thì khối thân/ngón tay bán kính ~5 cm vẫn quét qua cột ngay cả khi điểm TCP "sạch". Cụ thể: cột thật bán kính 3 cm, điểm guard chỉ từ chối khi `dist(TCP, trục cột) ≤ r_cột + margin 0.025 = 5,5 cm`, còn thân thật chiếm thêm hand_r 5 cm — dải 5 cm này chính là khoảng hở mà guard điểm không tính. Số đo: `min_clearance` của `point_guard` (tính với đỉnh cột thật) là 0,088 m nhưng vẫn 1/5 lượt va chạm; `body_guard` giữ 0 va chạm trên tuning. Chi phí của guard thân là từ chối nhiều chunk hơn → nhiều takeover hơn (14,2 so với 12,6/lượt trên tuning).
- C2, khối dời 4 cm trong lúc operator dừng tay, seed eval: `replan` 5/5 nhấc được khối (22,4 takeover/lượt, 472 bước), `resume` 0/5, không nhấc được khối nào (15,6 takeover/lượt, 319 bước). Giải thích: trong lúc tay bị giữ, khối đã dời 4 cm nhưng `resume` vẫn chạy tiếp quỹ đạo cũ ghi theo vị trí khối **cũ** — tay tới điểm hứng cũ, hụt khối (khối trượt khỏi bàn nâng), nên 0/5. `replan` quan sát lại bằng camera trên cao, nhận vị trí mới, thậm chí lùi về home khi bàn tay che khối (`replan_backoff`) và bay vòng qua đỉnh cột khi đường mới cắt cột (`replan_detour`); cái giá là gấp ~1,5 lần số bước (472 so với 319) và nhiều takeover hơn.
- Giới hạn của cảm biến (detector ngưỡng màu, sai số bán kính cột): detector chỉ là ngưỡng màu trên ảnh render sạch — không có nhiễu ánh sáng, không có vật cùng màu khác; bán kính cột ước lượng từ ảnh độ sâu thường **under-estimate** (trong mô phỏng 2D perception nhân bán kính với hệ số 0,35–0,8), và vị trí khối đo được lệch trung bình vài mm đến ~cm so với ground truth (`cube_err_cm` trong `results/arm.csv`). Hệ quả cho kết luận: mọi thiết kế guard ở trên chỉ tốt tương đối với *đầu vào cảm biến* này; nếu detector sai nhiều hơn (cột không thấy được, `post_seen=False`) thì cả guard thân lẫn guard điểm đều vô dụng, và margin 0.025 không bù nổi sai số hệ thống của cảm biến.

## 3. Trao quyền và dữ liệu (TN E)

Ba điều kiện expert trên seed eval. Mỗi ô: tới đích/5, takeover/lần, lỗi trong lượt chạy (`faults_run_mean`).

| `handback` | Đích dời | Operator | Tới đích | Takeover/lần | Lỗi/lượt |
|---|---|---|---|---|---|
| replan | không | expert | 5/5 | 1,6 | 0,0 |
| replan | có | expert | 5/5 | 1,6 | 0,0 |
| resume | có | expert | 4/5 | 1,6 | 2,0 |

- So `resume` với `replan` khi đích dời, có đối chứng đích không dời (metric: tới đích/5, takeover/lần, lỗi/lượt, seed eval, τ 0.02, margin 0.05, expert): khi đích dời 0.15, `replan` 5/5 tới đích với 0,0 lỗi/lượt còn `resume` 4/5 với 2,0 lỗi/lượt và 1 timeout — số bước trung bình tăng từ 21,2 lên 78,4. Đối chứng không dời: `replan` 5/5 với 19,2 bước, gần như bằng lượt có dời → cái giá cố định của replan là đúng HOLD_STEPS = 2 bước chờ, còn thiệt hại lớn nằm ở phía `resume` khi thế giới đã đổi.
- Cơ chế: sau takeover, `hand_back("resume")` trả `(belief, 0, False)` — policy giữ nguyên `prev` (chunk trước) và belief đích cũ, trong khi đích thật đã dời 0.15 trong lúc expert cầm lái. Policy lập kế hoạch về đích cũ, chạy gần tới nơi cũ thì vướng vật cản/đích mới lệch khỏi GOAL_TOL → τ/guard từ chối tiếp → người lại cầm lái → vòng lặp "plan cũ → từ chối → takeover" kéo dài (78,4 bước, 2,0 lỗi/lượt vì chunk về đích cũ tính là lỗi drift khi so với expert). `replan` trả `(ep.observe_goal(), HOLD_STEPS=2, True)`: belief mới đúng, đứng yên 2 bước chờ quan sát tươi, bỏ `prev` — nên tới đích trong ~21 bước. Cái giá của HOLD_STEPS: mỗi hand-back tiêu tốn đúng 2 bước không đi (16,7 % số bước một lượt 12-chu kỳ), vô hại khi đích không dời (đối chứng 19,2 bước so với 21,2 bước của replan có dời) nhưng đáng trả để không rơi vào vòng resume ở trên.
- Dữ liệu: trung bình mỗi lượt eval có **1,0–1,6 đoạn takeover** (`resume` move=True: 1,0 đoạn/lượt; `replan` cả hai điều kiện: 1,6 đoạn/lượt; surrogate 1,8), mỗi đoạn vài bước nhãn `"takeover"`. Các nhãn quyền này dùng được trong dữ liệu kiểu LeRobot như một trường thứ cấp trên từng frame (`authority`, `is_takeover`, `segment_id` như trong `authority_frames` của nhánh AV / `takeover_segments` của Robot): cắt dataset thành đoạn expert-chạy (dùng cho behaviour cloning) tách khỏi đoạn policy-chạy (dùng làm dữ liệu âm/đánh giá), hoặc ghép cặp (state trước takeover, action expert) làm dữ liệu sửa lỗi (error-recovery demos). Một rủi ro khi học từ chúng: đoạn expert là *demos được tuyển chọn khi policy đang gặp khó*, phân bố state lệch hẳn phân bố chạy tự do — học chúng như dữ liệu thường khiến policy quá phụ thuộc trạng thái "đã lỗi", và nhãn `"repair"` (nếu có) còn là hành vi *đứng yên* — một chính sách học nhầm hành vi đứng yên tại chỗ khi bất định là an toàn giả.

## 4. Giới hạn

Nêu 4 phần mô phỏng, mỗi phần một hệ quả cụ thể cho kết luận ở trên.

1. Policy: `toy_vla` chỉ là expert-script + nhiễu Gaussian 0.003 và ba lỗi tiêm sẵn (drift/spike/stale) theo tỉ lệ 0.3 — không phải VLA thật có visión-language. Hệ quả: cổng τ của tôi chỉ được đo trên *loại* bất đồng mà bộ sinh lỗi này tạo ra (bất đồng K mẫu đều, hiếm khi "confident cùng sai"); một VLA thật có thể sai một cách *tự tin và nhất quán* (chính là `confident` trong nhánh AV) và τ sẽ không thấy gì — kết luận "τ bắt drift/spike" không suy ra được cho VLA thật.
2. Detector: tay Panda "nhìn" qua detector ngưỡng màu trên render sạch, cột ước lượng từ đĩa đỉnh (`estimate_post`) — không nhiễu, không vật cản giả. Hệ quả: thắng lợi của `body_guard` (5/5, 0 va chạm) là **điều kiện trên cảm biến lý tưởng**; với detector học được trên ảnh thật, sai số bán kính có thể âm (thấy to) hoặc mất detection, và lựa chọn margin 0.025/hand_r 0.05 của tôi sẽ phải tối ưu lại theo phân bố sai số đo được thực sự.
3. Operator: "người" cầm lái là expert script (navigation function tốc độ 0.8·VMAX) — không trễ phản xạ, không sai. Hệ quả: mọi con số takeover/lần ở trên tính *chi phí vận hành* như thể mỗi takeover miễn phí và hoàn hảo; `SurrogateOperator` (bonus) cho thấy chỉ thêm nhiễu/là đã làm resume rơi từ 4/5 (expert) sang timeout và collision ở một số seed (tuning 4/5, có 1 va chạm) — vậy kết luận "resume kém khi đích dời" thậm chí còn **nghiêm trọng hơn** với người thật, nhưng con số takeover/lần 11,6 ở TN C là *dưới ước tính* chi phí nếu cầm lái thật phải chờ người phản ứng.
4. Độ trễ: trễ là tham số theo số bước (TN G chuyển thành trễ suy ra từ chi phí đo: 0,14 ms → 1 bước trên CPU này; dòng SmolVLA-trên-Orin 200 ms → 10 bước là **số báo cáo** trong arXiv 2611.36267, không đo ở đây). Hệ quả: kết luận "trễ 10 bước vẫn tới đích 5/5" (TN G, `smolvla_orin`) chỉ có giá trị trong mô phỏng trễ *định kỳ và biết trước*; trễ thật của VLA trên xe/tay máy biến thiên (p90 của tôi đã gấp 1,2 lần trung vị) và trễ biến thiên làm độ tuổi quan sát (`age_ms`) lúc guard kiểm không còn là hằng số — ngưỡng STALE_MS 100 ms của tôi sẽ phải đặt theo p99, không phải trung vị.

## 5. Bonus

- D · ensemble: AUROC tách chunk lỗi (τ = ∞, 5 seed tuning, tỉ lệ chunk lỗi 0.25): bất đồng K=5 thành viên `EnsembleVLA` đạt **0,88**, ACC một mẫu chỉ **0,14** (so với ngẫu nhiên 0,5 — tức phản tín hiệu). Chi phí đo (`time.perf_counter`, trung vị 16 lần): K=5 là 0,138 ms/lượt gọi, K=1 là 0,068 ms — bất đồng K mẫu đáng tin hơn gấp 6 lần về AUROC và chỉ tốn thêm ~0,07 ms.
- G · độ trễ: dòng **đo** `this_cpu`: 0,144 ms → trễ 1 bước (p90 0,169 ms); dòng **báo cáo** `smolvla_orin`: 200 ms → trễ 10 bước (không đo ở đây, từ arXiv 2611.36267). Hệ quả của số bước trễ: policy học được với τ 0.02 vẫn 5/5 tới đích ở cả hai profile, nhưng `smolvla_orin` (10 bước) tăng takeover/lần lên 4,0 tại n_exec=4 so với 1,8 của `this_cpu` — trễ cao làm mọi đánh giá dựa trên quan sát cũ hơn, nên guard/τ từ chối nhiều hơn.
- F · jerk: jerk (sai phân bậc ba) max quanh lần đổi quyền trung bình **0,0749** (n_switch = 2) so với biên chunk thường **0,0473** (n_boundary = 3) trên 5 seed tuning, τ 0.02 — jerk lúc đổi quyền cao hơn ~1,6 lần, đúng cơ chế "velocity discontinuity" khi expert nhảy vào giữa chunk.
- Sửa chunk: `margin --repair` trên seed tuning: không sửa (margin 0.05): 5/5, 1,0 takeover/lượt; có sửa (`repair_chunk`): 4/5, 0,2 takeover/lượt nhưng **1 va chạm** và 1,8 lỗi/lọt, bước trung bình 79,4 so với 22. Sửa chunk giữ prefix an toàn + đứng yên phần sau giúp giảm takeover nhưng để policy tự chạy phần đã sửa — phần đứng yên làm lượt kéo dài, chunk tiếp theo lại lỗi, và một lượt đã va chạm (metric: va chạm/5, takeover/lượt, seed tuning, margin sweep).
- Operator mô phỏng có lỗi: `handback --operator` (SurrogateOperator, seed eval, đích dời): `replan` + surrogate 5/5, 1,6 takeover/lượt (26,4 bước) so với `replan` + expert 5/5 với 21,2 bước — operator có nhiễu/trễ tốn thêm ~5 bước/lượt; `resume` + surrogate 5/5 nhưng 2,6 takeover/lượt (43,2 bước) so với expert 4/5 (78,4 bước) — thú vị là surrogate *cứu* được lượt resume ở eval (ngẫu nhiên của nhiễu operator), nhưng trên tuning nó gây 1 va chạm cho replan và resume. Kết luận: operator có lỗi làm cả hai mode chậm đi và kết quả ít ổn định hơn.

## Ghi nhận hỗ trợ

Trợ lý AI (Claude) hỗ trợ: giải thích đặc tả các TODO trong `solution.py`, hỗ trợ chạy thí nghiệm bằng `run_all.py` và tổng hợp số từ `results.json` vào báo cáo này.

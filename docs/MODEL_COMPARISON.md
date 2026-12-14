# Dùng model local khác & so sánh model

Tài liệu này giải thích cách thay `qwen3-coder-next` bằng model khác và những điểm cần lưu ý. Tốc độ (tok/s) chỉ là **ước tính**, cần đo lại bằng task thật trên máy của bạn.

## 1. Đổi model (không cần sửa code)

- Biến môi trường `LOCAL_EXECUTOR_MODEL`.
- `scripts/install_hpc.sh --model <base> --tuned-name <alias> --ctx <n> --profile shared|dedicated|gpu`.
- Đổi theo từng task: tham số `model` của `submit_task` / `executor_ask`.
- `executor_health` kiểm tra model đã có trên server chưa.
- Dùng llama-server/vLLM: `LOCAL_EXECUTOR_BACKEND=openai` + `LOCAL_EXECUTOR_BASE_URL`.

## 2. Những chỗ dễ hỏng khi dùng model khác

1. **Cần model hỗ trợ tool calling.** `run_react_turn` luôn gửi `tools=`. Model không có tool template (vd. `deepseek-coder-v2`) bị Ollama trả HTTP 400 "does not support tools". Parser dự phòng chỉ hiểu `<tool_call>{json}</tool_call>`.
2. **Model suy luận (R1-Distill)** sinh `<think>…</think>`, bị đưa nguyên vào lịch sử hội thoại và `summary`.
3. **Temperature cố định 0.1.** DeepSeek khuyến nghị 0.5–0.7 cho R1; để thấp dễ lặp.
4. `roles.py` ghi cứng tên "Qwen3-Coder-Next" trong system prompt.
5. Resource Guard mặc định yêu cầu ≥150GB RAM trống; quá chặt với model nhỏ (chỉnh `LOCAL_EXECUTOR_MIN_FREE_RAM_GB`).
6. **vLLM/SGLang cần GPU từ sm_70 trở lên.** GPU Pascal (vd. P100) chỉ chạy được Ollama hoặc llama.cpp.

## 3. So sánh model (Q4_K_M)

Lưu ý: R1 Distill 70B làm từ Llama-3.3-70B, không phải Qwen.

| Model | Active | Q4 | Tool calling (Ollama) | Ghi chú |
|---|---|---|---|---|
| qwen3-coder-next | 3B (MoE 80B) | ~51GB | ✅ tốt | Tốt nhất; cần nhiều VRAM/RAM |
| **qwen3-coder:30b** | ~3.3B (MoE) | ~19GB | ✅ tốt | **Bản nhẹ nên chọn trước** |
| Qwen2.5-Coder 7B | 7B | ~4.7GB | ✅ nhưng hay sai khi lặp dài | Việc nhỏ, chỉ rõ ràng |
| Qwen2.5-Coder 14B | 14B | ~9GB | ✅ | Model dense nên chọn |
| DeepSeek-Coder-V2-Lite | 2.4B (MoE 16B) | ~10GB | ❌ | Cần chế độ tool qua prompt |
| R1-Distill-Qwen 7B | 7B | ~4.7GB | ⚠️ yếu | Không hợp |
| R1-Distill-Qwen 14B | 14B | ~9GB | ⚠️ yếu | Chỉ cho `researcher` |
| R1-Distill-Qwen 32B | 32B | ~20GB | ⚠️ yếu | Phân tích/debug, cần GPU |
| R1-Distill-Llama 70B | 70B | ~43GB | ⚠️ yếu | Không đáng |

- **Trên CPU, tốc độ phụ thuộc số tham số active**, không phải tổng. MoE luôn nhanh hơn dense cùng cỡ.
- Vòng lặp ReAct cần tool calling ổn định qua 8–12 bước; R1-Distill không hợp với developer/tester.

## 4. Model nhẹ có thay được model nặng?

Được nếu task được chia nhỏ và chỉ rõ (Lead lập kế hoạch và review).

| Loại task | 7B | 14B | 30B/80B MoE |
|---|---|---|---|
| Sửa 1 hàm, đã biết file/dòng/lệnh test | ✅ | ✅ | ✅ |
| Viết test theo mẫu | ⚠️ | ✅ | ✅ |
| Đọc log/code dài rồi tóm tắt | ⚠️ | ✅ | ✅ |
| Sửa nhiều file, tự tìm chỗ sửa | ❌ | ⚠️ | ✅ |
| Gọi tool liên tục 8–12 bước | ❌ | ⚠️ | ✅ |

Nên đo **tỉ lệ task qua được test** thay vì đoán, vì worker sai nhiều thì Lead tốn thêm token review.

## 5. Công cụ chạy model

| Công cụ | Nhận xét |
|---|---|
| Ollama | Dễ nhất, repo hỗ trợ sẵn, tự chia model qua nhiều GPU |
| llama.cpp `llama-server` | Tinh chỉnh sâu (`--tensor-split`, `--jinja` cho tool calling); dùng qua backend `openai` |
| vLLM / SGLang | Nhanh khi nhiều agent song song, nhưng cần GPU sm_70+ |

## 6. Gợi ý vai trò agent

| Vai trò | Việc | Quyền |
|---|---|---|
| `developer` / `tester` (có sẵn) | sửa code, viết test | ghi + shell |
| `log_analyst` | đọc log, tìm nguyên nhân lỗi | chỉ đọc |
| `pipeline_dev` | sửa pipeline, chạy thử ở chế độ stub | ghi + shell hạn chế |
| `qc_reporter` | tóm tắt báo cáo QC | chỉ đọc |
| `researcher` (có sẵn) | khảo sát codebase/tài liệu dài | chỉ đọc |

- Dữ liệu nhạy cảm chỉ để model local đọc; model local tóm tắt rồi mới gửi cho Lead.
- Local làm sai 2 lần thì chuyển về Lead (mở rộng `hpc_busy_fallback_to_lead`).
- Giữ 1–2 model cố định trên GPU, tránh đổi model liên tục vì tốn thời gian nạp.

## 7. Việc nên làm trong code (đề xuất)

1. `model_profiles.py`: profile theo model (`temperature`, `num_ctx`, `native_tools`, `reasoning`).
2. Lọc `<think>` trước khi lưu vào lịch sử.
3. Chế độ tool qua prompt khi `native_tools=False`.
4. Chọn model theo vai trò: `LOCAL_EXECUTOR_MODEL_DEVELOPER|TESTER|RESEARCHER`.
5. Bỏ tên model ghi cứng trong `roles.py`.
6. `scripts/bench_models.sh`: chạy cùng một task với nhiều model, ghi tỉ lệ thành công, số bước, tok/s.

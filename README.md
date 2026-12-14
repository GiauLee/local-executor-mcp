# `local-executor-mcp` (v2 — Multi-Agent Async Edition)

Hệ thống cầu nối **Model Context Protocol (MCP)** không phụ thuộc thư viện ngoài (**Python 3.10+ stdlib only**) cho phép **Model lớn (Gemini Antigravity / Claude Code)** đóng vai trò **Tech Lead & Reviewer**, tự động điều phối và trao đổi 2 chiều với các **Worker Agent chạy bằng model local trên HPC (như `Qwen3-Coder-Next`)**.

> **Triết lý cốt lõi:** Source code luôn nằm tại máy làm việc (Laptop hoặc HPC) · Model trên HPC chỉ đảm nhiệm suy luận AI qua đường hầm SSH mã hóa · Không cần upload repo lên HPC · Bảo vệ an toàn cho máy HPC dùng chung pipeline (Nextflow, Slurm, v.v.).

---

## Kiến trúc tổng thể (Hub-and-Spoke)

```mermaid
flowchart LR
    subgraph LAPTOP["Laptop / Máy cá nhân (Source code tại chỗ)"]
        LEAD["Tech Lead\n(Claude Code / Gemini Antigravity)"]
        MCP["local-executor-mcp v2\n(SQLite Async Queue · Roles · Worktree · Secret Filter)"]
        WS["Files & Terminal\n(Workspace / .agent-worktrees)"]
        LEAD <-->|"7 MCP Tools (Stdio JSON-RPC)"| MCP
        MCP <-->|"Read/Write/Edit/Shell"| WS
    end

    subgraph HPC["Máy chủ HPC (Inference Hub)"]
        LLM["Ollama / vLLM / SGLang\n(127.0.0.1:11434)\nQwen3-Coder-Next"]
        MON["HPC Resource Monitor Sidecar\n(127.0.0.1:11435)\nRAM & CPU Load Guard"]
    end

    MCP <-->|"SSH Tunnel (-L 11434 & -L 11435)"| LLM
    MCP <-->|"Fail-Fast Check"| MON
```

---

## Tính năng chính (v2.0.0)

- **Zero External Dependencies:** Thuần Python 3.10+ chuẩn thư viện (`sqlite3`, `urllib`, `http.server`, `subprocess`, `threading`) — không cần `pip install`, không xung đột môi trường conda/venv.
- **Async Job Queue (SQLite WAL):** `submit_task` trả về `job_id` trong `< 50 ms`, chấm dứt hoàn toàn lỗi timeout 3 phút của MCP client trên các tác vụ chạy CPU lâu.
- **3 vai trò Worker chuyên biệt (`roles.py`):**
  - `developer`: viết/sửa code, tạo file, chạy lệnh kiểm chứng.
  - `tester`: chuyên viết và chạy test (`pytest`, `unittest`, `cargo test`), báo cáo lỗi chi tiết.
  - `researcher`: chế độ **chỉ đọc tuyệt đối** (`allow_write=false`, `allow_shell=false`) giúp khảo sát codebase/log dài trên máy cá nhân rồi tóm tắt lại cho Tech Lead nhằm tiết kiệm token cloud.
- **Cô lập nhánh bằng `git worktree` (`worktree.py`):** Bật `use_worktree=true` để mỗi job chạy trên nhánh tạm `agent/<job_id>` trong `.agent-worktrees/` — nhánh chính hoàn toàn sạch sẽ cho tới khi Tech Lead duyệt `git diff`.
- **Bảo mật & Chống lộ Secret (`security.py`):**
  - Khóa phạm vi thư mục (`workdir`, chặn path traversal & symlink thoát biên).
  - Chặn đọc các file nhạy cảm (`.env`, `*.pem`, `*.key`, `id_rsa`, `credentials.json`...).
  - Tự che (`[REDACTED]`) các chuỗi API key / token (`sk-`, `ghp_`, `AIza`, `Bearer`, `password=...`) trước khi gửi lên HPC.
  - Chặn `git commit`, `git push`, `git reset --hard` và các lệnh xóa nguy hiểm.
- **Bảo vệ HPC dùng chung Nextflow (`hpc_monitor.py` + systemd cgroups):**
  - Profile `shared`: `Nice=19`, `IOSchedulingClass=idle`, khóa CPU Socket 0 (`CPUQuota=1600%`), trần RAM (`MemoryMax=80G`), `OOMScoreAdjust=500`, tự trả RAM sau `30m` rảnh (`OLLAMA_KEEP_ALIVE=30m`).
  - **Fail-Fast Resource Guard:** Khi RAM trống HPC dưới ngưỡng hoặc CPU tải nặng, `submit_task` / `executor_health` lập tức trả `hpc_busy_fallback_to_lead` để Tech Lead tự xử lý ngay không phải chờ; khi máy trống lại, Qwen tự động sẵn sàng nhận task.
- **Tương thích đa nền tảng:** Dùng chung cho **Antigravity (VS Code / CLI)** lẫn **Claude Code**, và hỗ trợ cả **Ollama** (CPU/GPU) lẫn **OpenAI-compatible API** (`vLLM` / `SGLang` / `llama-server`).

---

## Chọn cấu hình & Model khuyến nghị

| Loại máy chủ HPC | Model khuyên dùng | Profile cài đặt | Tốc độ tham khảo |
| :--- | :--- | :--- | :--- |
| **CPU-only dùng chung (Nextflow, ≥128 GB RAM)** | `qwen3-coder-next` (80B / 3B active MoE, ~51 GB) | `--profile shared` | ~3–5 tok/s gen, ~25 tok/s prefill *(chạy nền Async rất ổn)* |
| **CPU-only máy riêng (nhiều RAM)** | `qwen3-coder-next` hoặc `qwen3-coder:30b` (~19 GB) | `--profile dedicated` | ~3–8 tok/s |
| **Server có GPU (VRAM ≥48–80 GB)** | `qwen3-coder-next` (Ollama hoặc `vLLM`/`SGLang`) | `--profile gpu` | ~60–150+ tok/s *(chạy song song 4+ Agent mượt)* |

---

## Cài đặt nhanh

### Phần A: Cài đặt trên Máy chủ HPC (Inference Hub)

Không cần quyền `root`. Chạy 2 lệnh sau trên máy chủ HPC:

```bash
git clone https://github.com/GiauLee/local-executor-mcp.git ~/local-executor-mcp
cd ~/local-executor-mcp

# 1 lệnh tự động: cài Ollama (nếu chưa có), thiết lập systemd user service,
# tải qwen3-coder-next, tạo profile tối ưu, bật HPC Monitor (:11435),
# đăng ký MCP cho Antigravity & Claude Code, và chạy unit test!
bash scripts/install_hpc.sh \
  --install-ollama \
  --models-dir /đường/dẫn/lưu/model/ollama_models \
  --model qwen3-coder-next \
  --profile shared
```

**Các tùy chọn phổ biến của `install_hpc.sh`:**
- `--models-dir <path>`: đặt thư mục lưu file model (rất tiện khi ổ `/` nhỏ và muốn lưu trên ổ dung lượng lớn như `/mnt/data/$USER/ollama_models`).
- `--profile shared | dedicated | gpu`: chọn chế độ nhường Nextflow (`shared`), CPU riêng (`dedicated`) hoặc GPU (`gpu`).
- `--min-free-ram 150 --max-load 45`: ngưỡng Fail-Fast của HPC Resource Monitor.
- `--skip-pull`: bỏ qua bước tải model nếu máy đã có sẵn model.

Kiểm tra trạng thái & đo tốc độ trên HPC:
```bash
bash scripts/ollama_hpc.sh status
bash scripts/ollama_hpc.sh bench
```

---

### Phần B: Cài đặt trên Máy cá nhân / Laptop Linux (Antigravity VS Code & Claude Code)

#### 1. Tải repo và chạy script cài tự động
```bash
git clone https://github.com/GiauLee/local-executor-mcp.git ~/local-executor-mcp
cd ~/local-executor-mcp
bash pc_setup/install_pc.sh
```
Script sẽ tự động:
- Gắn `local-executor` v2 vào `~/.gemini/config/mcp_config.json` (và `~/.gemini/antigravity/mcp_config.json`) mà **không ghi đè** các MCP server khác.
- Cài Skill điều phối tự động `local-executor-collab` vào `~/.gemini/config/skills/local-executor-collab/SKILL.md`.
- Nếu máy có **Claude Code CLI (`claude`)**, tự động đăng ký luôn `local-executor` ở mức user scope (hoặc chạy riêng `bash examples/claude_code_mcp.sh`).
- Chạy kiểm thử unit test ngay trên Laptop.

#### 2. Mở đường hầm SSH kép sang HPC (cổng `11434` Ollama + `11435` Resource Monitor)
```bash
~/local-executor-mcp/pc_setup/start_tunnel.sh <user>@<địa-chỉ-hpc>
```
*(Hoặc copy mẫu cấu hình tại [examples/ssh_config.example](examples/ssh_config.example) vào `~/.ssh/config` rồi chạy `ssh -N hpc-ai`.)*

Kiểm tra kết nối từ Laptop:
```bash
curl -s http://127.0.0.1:11434/api/tags && echo
curl -s http://127.0.0.1:11435/health && echo
```

#### 3. Kích hoạt trong IDE / CLI
- **Antigravity (VS Code):** Mở **Additional Options (`...`) > MCP Servers > Refresh** → xác nhận `local-executor` có đủ **7 tools**.
- **Claude Code:** Chạy `claude mcp list` để xác nhận `local-executor` ở trạng thái Connected.

---

## Danh sách 7 MCP Tools (v2)

| Tool | Chức năng |
| :--- | :--- |
| `executor_health` | Kiểm tra kết nối HPC inference server, live RAM/CPU từ sidecar `:11435`, danh sách role và hàng đợi job. |
| `submit_task` | Giao job bất đồng bộ (`role`: `developer` / `tester` / `researcher`, tùy chọn `use_worktree=true`). Trả ngay `job_id` hoặc `hpc_busy_fallback_to_lead`. |
| `get_task_status` | Xem tiến độ live (`current_step`, `files_changed`, `elapsed_sec`) hoặc nhận kết quả cuối cùng kèm `git diff` và log lệnh (hỗ trợ `wait_sec` 0–30s). |
| `reply_task` | Gửi phản hồi review, trả lời câu hỏi `needs_clarification` hoặc yêu cầu sửa tiếp vào đúng `job_id` cũ (giữ nguyên hội thoại & worktree). |
| `cancel_task` | Hủy job đang chờ/chạy và tùy chọn dọn nhánh tạm (`cleanup_worktree=true`). |
| `list_tasks` | Liệt kê tất cả job đang chạy/đã hoàn tất trong SQLite Queue. |
| `executor_ask` | Hỏi nhanh chế độ chỉ đọc (không ghi file, không chạy shell). |

---

## Chuyển sang máy GPU (`vLLM` / `SGLang` / `llama-server`)

Không cần sửa bất kỳ dòng code Python nào. Xem mẫu tại [examples/vllm_gpu.env.example](examples/vllm_gpu.env.example) và đổi biến môi trường trong cấu hình MCP:
```env
LOCAL_EXECUTOR_BACKEND=openai
LOCAL_EXECUTOR_BASE_URL=http://127.0.0.1:8000/v1
LOCAL_EXECUTOR_MODEL=Qwen/Qwen3-Coder-Next
LOCAL_EXECUTOR_CONCURRENCY=4
```

---

## Cấu trúc mã nguồn

```text
local-executor-mcp/
├── server.py                  # Stdio MCP JSON-RPC 2.0 server v2 (7 tools)
├── job_manager.py             # Async SQLite Queue (WAL) & worker pool
├── agent_loop.py              # ReAct tool-calling loop, progress hooks & cancellation
├── roles.py                   # 3 vai trò developer / tester / researcher tối ưu cho CPU
├── local_tools.py             # Bộ tool cục bộ (list/search/read/write/edit/shell)
├── security.py                # Sandbox đường dẫn, chặn file nhạy cảm, lọc secret & khóa git commit/push
├── worktree.py                # Cô lập workspace bằng git worktree & thu git diff
├── llm_client.py              # Adapter đa backend (Ollama + OpenAI-compatible vLLM/SGLang)
├── ollama_client.py           # Backwards-compatible shim
├── hpc_monitor.py             # Sidecar đọc RAM/CPU load trên HPC (127.0.0.1:11435)
├── scripts/
│   ├── install_hpc.sh         # Script cài tự động 1 lệnh cho máy chủ HPC mới
│   ├── ollama_hpc.sh          # Điều khiển start/stop/status/bench cho Ollama Hub
│   └── Modelfile.qwen3-coder-next-hpc
├── pc_setup/
│   ├── install_pc.sh          # Script cài tự động cho Laptop Linux (Antigravity + Claude Code)
│   ├── start_tunnel.sh        # SSH Tunnel kép (:11434 + :11435) tự động nối lại
│   ├── SKILL.md               # Skill hướng dẫn Tech Lead điều phối tự động
│   ├── mcp_config.pc.example.json
│   └── README_PC.md
├── examples/
│   ├── ssh_config.example
│   ├── vllm_gpu.env.example
│   └── claude_code_mcp.sh
└── tests/
    └── test_local_executor.py # Bộ unit test đầy đủ (sandbox, secret filter, worktree, async queue, MCP)
```

---

> Muốn dùng model khác (Qwen2.5-Coder, DeepSeek, R1-Distill…)? Xem [docs/MODEL_COMPARISON.md](docs/MODEL_COMPARISON.md).

## Chạy kiểm thử

```bash
python3 -m unittest discover -s tests -v
```

## License

MIT License — xem chi tiết tại [LICENSE](LICENSE).

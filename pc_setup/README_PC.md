# Hướng dẫn cài đặt `local-executor-mcp` v2 trên Laptop Linux (Antigravity VS Code & Claude Code)

Phiên bản **v2 (Multi-Agent Async Edition)** hỗ trợ:
- **7 MCP tools bất đồng bộ** (`executor_health`, `submit_task`, `get_task_status`, `reply_task`, `cancel_task`, `list_tasks`, `executor_ask`) — không bao giờ chạm timeout 3 phút.
- **SQLite Queue (WAL)** + **3 vai trò chuyên biệt** (`developer`, `tester`, `researcher`).
- **Cô lập bằng `git worktree`** (`use_worktree=true`) + **Secret Redactor** (chặn `.env`/key, che API token).
- **HPC Resource Sidecar (`:11435`)**: Laptop tự biết khi HPC bận Nextflow để Fail-Fast giao lại cho Model Lead ngay.
- Dùng chung được cho **cả Antigravity (VS Code) lẫn Claude Code**, và tương thích cả **Ollama** lẫn **OpenAI API (`vLLM`/`SGLang`/`llama-server`)**.

---

## Bước 1: Copy thư mục `local-executor-mcp` từ HPC về Laptop Linux

```bash
git clone https://github.com/GiauLee/local-executor-mcp.git ~/local-executor-mcp
# Hoặc copy trực tiếp từ HPC:
# scp -r <user>@<địa-chỉ-hpc>:~/local-executor-mcp ~/local-executor-mcp
```

## Bước 2: Chạy script cài đặt tự động (1 lệnh)

```bash
cd ~/local-executor-mcp
bash pc_setup/install_pc.sh
```

Script sẽ tự động:
1. Đăng ký `local-executor` v2 vào cấu hình Antigravity (`~/.gemini/config/mcp_config.json` & `~/.gemini/antigravity/mcp_config.json`).
2. Cài Skill điều phối Multi-Agent v2 (`~/.gemini/config/skills/local-executor-collab/SKILL.md`).
3. Nếu máy có sẵn **Claude Code CLI (`claude`)**, tự động đăng ký luôn `local-executor` ở mức user scope.
4. Chạy bộ unit test kiểm tra toàn bộ sandbox, secret filter, worktree và SQLite queue ngay trên Laptop.

*(Nếu sau này mới cài Claude Code, chỉ cần chạy lại lệnh sau trên Laptop)*:
```bash
claude mcp add --scope user local-executor \
  -e LOCAL_EXECUTOR_BACKEND=ollama \
  -e OLLAMA_BASE_URL=http://127.0.0.1:11434 \
  -e HPC_MONITOR_URL=http://127.0.0.1:11435/health \
  -e LOCAL_EXECUTOR_MODEL=qwen3-coder-next-hpc \
  -e LOCAL_EXECUTOR_CONCURRENCY=1 \
  -- python3 ~/local-executor-mcp/server.py
```

## Bước 3: Mở đường hầm SSH kép (Ollama `:11434` + HPC Monitor `:11435`)

```bash
~/local-executor-mcp/pc_setup/start_tunnel.sh <user>@<địa-chỉ-hpc>
```

Hoặc cấu hình gọn trong `~/.ssh/config` trên Laptop:
```sshconfig
Host hpc-ai
    HostName <địa-chỉ-hpc>
    User <user>
    LocalForward 127.0.0.1:11434 127.0.0.1:11434
    LocalForward 127.0.0.1:11435 127.0.0.1:11435
    ServerAliveInterval 30
    ServerAliveCountMax=3
```

Kiểm tra nhanh cả 2 cổng từ Laptop:
```bash
curl -s http://127.0.0.1:11434/api/tags
curl -s http://127.0.0.1:11435/health
```

## Bước 4: Kích hoạt & sử dụng
- **Antigravity (VS Code):** Bấm **Additional Options (`...`) > MCP Servers > Refresh** → kiểm tra `local-executor` hiện đủ **7 tool**.
- **Claude Code:** Chạy `claude mcp list` kiểm tra `local-executor` ở trạng thái Connected, sau đó giao việc như Tech Lead bình thường.

## Chuyển sang GPU (`vLLM` / `SGLang`) sau này (không cần sửa code)
Chỉ cần đổi 3 biến môi trường trong cấu hình MCP:
- `LOCAL_EXECUTOR_BACKEND=openai`
- `LOCAL_EXECUTOR_BASE_URL=http://127.0.0.1:8000/v1`
- `LOCAL_EXECUTOR_CONCURRENCY=4`

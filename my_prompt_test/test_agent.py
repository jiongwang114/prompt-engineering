"""
test_agent.py — Prompt Engineering 测试脚本

工作流程:
    1. 读取 prompts/system_prompt.txt  →  系统提示词(角色和规则)
    2. 读取 test_cases/case_1.txt       →  用户消息(包含指令+待处理文本)
    3. 调用 DeepSeek API
    4. 打印结果到屏幕
    5. 保存日志到 logs/ 目录

用法:
    python test_agent.py                        # 使用默认文件
    python test_agent.py --prompt my_prompt.txt  # 指定系统提示词文件
    python test_agent.py --case case_2.txt       # 指定测试用例文件
    python test_agent.py -p p.txt -c c.txt       # 同时指定两个文件
"""

import os
import sys
import json
import argparse
from datetime import datetime, timezone, timedelta
from pathlib import Path

# 修复 Windows 终端 GBK 编码问题
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# ---------- 路径配置 ----------
BASE_DIR = Path(__file__).parent
PROMPTS_DIR = BASE_DIR / "prompts"
TEST_CASES_DIR = BASE_DIR / "test_cases"
LOG_DIR = BASE_DIR / "logs"

# 默认文件
DEFAULT_SYSTEM_PROMPT = PROMPTS_DIR / "system_prompt.txt"
DEFAULT_TEST_CASE = TEST_CASES_DIR / "case_1.txt"

# 时区
LOCAL_TZ = timezone(timedelta(hours=8))


def now() -> str:
    return datetime.now(LOCAL_TZ).strftime("%Y-%m-%d %H:%M:%S")


def timestamp() -> str:
    return datetime.now(LOCAL_TZ).strftime("%Y%m%d_%H%M%S")


# ============================================================
# API 调用
# ============================================================

def load_api_key() -> str:
    """从 .env 文件加载 API Key, 并验证格式"""
    key = ""
    env_file = BASE_DIR / ".env"
    if env_file.exists():
        with open(env_file, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line.startswith("DEEPSEEK_API_KEY="):
                    key = line.split("=", 1)[1].strip().strip('"').strip("'")
    if not key:
        key = os.environ.get("DEEPSEEK_API_KEY", "")

    # 验证: 必须是纯ASCII, 以 sk- 开头, 不是占位符
    if key and not key.isascii():
        print(f"[WARNING] API Key 包含非英文字符, 请检查 .env 文件")
        return ""
    if key and "your-" in key.lower():
        print(f"[WARNING] 检测到占位符 API Key, 请替换为真实 Key")
        return ""
    return key


def call_deepseek(system_prompt: str, user_message: str, api_key: str) -> dict:
    """
    调用 DeepSeek Reasoner API (R1 推理模型, 自带思考能力, 自动返回 reasoning_content)

    返回: {"success": bool, "content": str, "reasoning": str, "usage": dict, "error": str}
    """
    try:
        from openai import OpenAI
    except ImportError:
        return {
            "success": False,
            "content": "",
            "reasoning": "",
            "usage": {},
            "error": "请先安装 openai 库: pip install openai",
        }

    client = OpenAI(
        api_key=api_key,
        base_url="https://api.deepseek.com",
    )

    # 构建请求参数
    params = {
        "model": "deepseek-reasoner",
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message},
        ],
    }

    response = client.chat.completions.create(**params)

    # 提取思考内容 (DeepSeek 思考模式下返回)
    reasoning = ""
    msg = response.choices[0].message
    if hasattr(msg, "reasoning_content") and msg.reasoning_content:
        reasoning = msg.reasoning_content

    # 提取 token 用量 (含思考 token)
    usage = {
        "prompt_tokens": response.usage.prompt_tokens,
        "completion_tokens": response.usage.completion_tokens,
        "total_tokens": response.usage.total_tokens,
    }
    # DeepSeek 思考模式下的 reasoning_tokens 在 completion_tokens_details 里
    if hasattr(response.usage, "completion_tokens_details"):
        details = response.usage.completion_tokens_details
        if hasattr(details, "reasoning_tokens"):
            usage["reasoning_tokens"] = details.reasoning_tokens

    return {
        "success": True,
        "content": msg.content,
        "reasoning": reasoning,
        "usage": usage,
        "error": "",
    }


# ============================================================
# 日志保存
# ============================================================

def save_log(system_prompt: str, user_message: str, result: dict):
    """保存测试日志到 logs/ 目录"""
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    ts = timestamp()

    log_entry = {
        "timestamp": now(),
        "system_prompt": system_prompt,
        "user_message": user_message,
        "response": result.get("content", ""),
        "reasoning": result.get("reasoning", ""),
        "usage": result.get("usage", {}),
        "success": result.get("success", False),
        "error": result.get("error", ""),
    }

    # JSON 格式
    json_path = LOG_DIR / f"log_{ts}.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(log_entry, f, ensure_ascii=False, indent=2)

    # 可读文本格式
    txt_path = LOG_DIR / f"log_{ts}.txt"
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(f"测试时间: {log_entry['timestamp']}\n")
        f.write(f"调用状态: {'成功' if result.get('success') else '失败'}\n")
        if result.get("error"):
            f.write(f"错误信息: {result['error']}\n")
        if result.get("usage"):
            u = result["usage"]
            f.write(f"Token消耗: 输入={u['prompt_tokens']}, 输出={u['completion_tokens']}, 总计={u['total_tokens']}\n")
            if u.get("reasoning_tokens", 0) > 0:
                f.write(f"  其中思考Token: {u['reasoning_tokens']}\n")
        f.write("\n")
        f.write("=" * 60 + "\n")
        f.write("[System Prompt]\n")
        f.write("=" * 60 + "\n")
        f.write(system_prompt + "\n\n")
        f.write("=" * 60 + "\n")
        f.write("[User Message]\n")
        f.write("=" * 60 + "\n")
        f.write(user_message + "\n\n")

        if log_entry["reasoning"]:
            f.write("=" * 60 + "\n")
            f.write("[模型思考过程]\n")
            f.write("=" * 60 + "\n")
            f.write(log_entry["reasoning"] + "\n\n")

        f.write("=" * 60 + "\n")
        f.write("[模型响应]\n")
        f.write("=" * 60 + "\n")
        f.write(log_entry["response"] + "\n")

    return json_path, txt_path


# ============================================================
# 主函数
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="Prompt Engineering 测试脚本 - 调用 DeepSeek API"
    )
    parser.add_argument(
        "-p", "--prompt",
        default=str(DEFAULT_SYSTEM_PROMPT),
        help=f"系统提示词文件路径 (默认: {DEFAULT_SYSTEM_PROMPT})",
    )
    parser.add_argument(
        "-c", "--case",
        default=str(DEFAULT_TEST_CASE),
        help=f"测试用例文件路径 (默认: {DEFAULT_TEST_CASE})",
    )
    args = parser.parse_args()

    system_prompt_path = Path(args.prompt)
    test_case_path = Path(args.case)

    # ── 打印运行信息 ──
    print("=" * 60)
    print("  Prompt Engineering 测试")
    print("=" * 60)
    print(f"  时间: {now()}")
    print(f"  System Prompt: {system_prompt_path}")
    print(f"  Test Case:     {test_case_path}")
    print("=" * 60)

    # ── 读取 System Prompt ──
    if not system_prompt_path.exists():
        print(f"\n[ERROR] 找不到系统提示词文件: {system_prompt_path}")
        return
    with open(system_prompt_path, "r", encoding="utf-8") as f:
        system_prompt = f.read().strip()
    if not system_prompt:
        print("\n[ERROR] 系统提示词文件为空!")
        return

    # ── 读取 Test Case ──
    if not test_case_path.exists():
        print(f"\n[ERROR] 找不到测试用例文件: {test_case_path}")
        return
    with open(test_case_path, "r", encoding="utf-8") as f:
        user_message = f.read().strip()
    if not user_message:
        print("\n[ERROR] 测试用例文件为空!")
        return

    # ── 打印完整 Prompt ──
    print(f"\n{'─' * 60}")
    print("[System Prompt]")
    print(f"{'─' * 60}")
    print(system_prompt)
    print(f"\n{'─' * 60}")
    print("[User Message]")
    print(f"{'─' * 60}")
    print(user_message)
    print(f"{'─' * 60}")

    # ── 加载 API Key ──
    api_key = load_api_key()
    if not api_key:
        print("\n[WARNING] 未找到 DEEPSEEK_API_KEY")
        print("请在 my_prompt_test/.env 文件中设置: DEEPSEEK_API_KEY=sk-xxx")
        print("或设置环境变量: set DEEPSEEK_API_KEY=sk-xxx")
        
    else:
        # ── 调用 DeepSeek API ──
        print("\n[*] 正在调用 DeepSeek API...\n")
        result = call_deepseek(system_prompt, user_message, api_key)

    # ── 先打印思考过程（模型内部先思考,再回答）──
    if result.get("reasoning"):
        print(f"\n{'─' * 60}")
        print("[模型思考过程]")
        print(f"{'─' * 60}")
        print(result["reasoning"])
        print(f"{'─' * 60}")

    # ── 再打印最终回答 ──
    print(f"\n{'─' * 60}")
    print("[模型响应]")
    print(f"{'─' * 60}")
    print(result["content"])
    print(f"{'─' * 60}")

    if result.get("usage"):
        u = result["usage"]
        if u["total_tokens"] > 0:
            print(f"Token: 输入={u['prompt_tokens']}, 输出={u['completion_tokens']}, 总计={u['total_tokens']}")
            if u.get("reasoning_tokens", 0) > 0:
                print(f"       其中思考Token={u['reasoning_tokens']}")

    if result.get("error"):
        print(f"错误: {result['error']}")

    # ── 保存日志 ──
    json_path, txt_path = save_log(system_prompt, user_message, result)
    print(f"\n[OK] 日志已保存:")
    print(f"     JSON: {json_path}")
    print(f"     TXT:  {txt_path}")


if __name__ == "__main__":
    main()

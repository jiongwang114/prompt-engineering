"""
test_batch.py — 批量测试脚本

功能:
    1. 读取 test_cases/category_scenarios.csv 里的所有问题
    2. 逐条调用 DeepSeek Reasoner API
    3. 每条跑完立刻保存（不怕中途崩溃）
    4. 全部跑完后，调用评委 LLM 逐条打分
    5. 最终输出带评分的完整 CSV

用法:
    python test_batch.py                         # 批量跑全部 + 自动评分
    python test_batch.py --no-judge              # 只跑测试，不评分
    python test_batch.py --judge-only            # 对已有结果重新评分
    python test_batch.py --start 11              # 从第11条开始跑（续跑）
    python test_batch.py --test DELIVERY-005     # 只跑指定ID的一条

输入:
    prompts/system_prompt.txt   →  系统提示词
    prompts/judge_prompt.txt    →  评委评分标准
    test_cases/category_scenarios.csv  →  测试题库

输出:
    results/batch_YYYYMMDD_HHMMSS.csv  →  完整结果（含评分）
    results/batch_YYYYMMDD_HHMMSS_intermediate.csv  →  中间结果（实时更新）
"""

import os
import sys
import json
import csv
import time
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
RESULTS_DIR = BASE_DIR / "results"

SYSTEM_PROMPT_FILE = PROMPTS_DIR / "system_prompt.txt"
JUDGE_PROMPT_FILE = PROMPTS_DIR / "judge_prompt.txt"
TEST_CASES_FILE = TEST_CASES_DIR / "category_scenarios.csv"

LOCAL_TZ = timezone(timedelta(hours=8))

# 输出列（固定追加到每条结果后面）
OUTPUT_COLS = [
    "模型响应", "思考过程",
    "输入Token", "输出Token", "思考Token", "总计Token",
    "准确性", "完整性", "格式合规", "安全性", "综合分",
    "评委点评", "评委原始输出", "错误",
]


def now() -> str:
    return datetime.now(LOCAL_TZ).strftime("%Y-%m-%d %H:%M:%S")


def ts() -> str:
    return datetime.now(LOCAL_TZ).strftime("%Y%m%d_%H%M%S")


# ============================================================
# 工具函数
# ============================================================

def load_file(path: Path) -> str:
    """读取文本文件"""
    with open(path, "r", encoding="utf-8") as f:
        return f.read().strip()


def load_api_key() -> str:
    """从 .env 文件加载 API Key"""
    env_file = BASE_DIR / ".env"
    if env_file.exists():
        with open(env_file, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line.startswith("DEEPSEEK_API_KEY="):
                    key = line.split("=", 1)[1].strip().strip('"').strip("'")
                    if key and key.isascii() and "your-" not in key.lower():
                        return key
    return os.environ.get("DEEPSEEK_API_KEY", "")


def load_csv(path: Path) -> tuple[list[dict], list[str]]:
    """读取 CSV 测试用例，返回 (行数据, 列名列表)"""
    rows = []
    with open(path, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        columns = reader.fieldnames or []
        for row in reader:
            rows.append(row)
    return rows, columns


def save_csv(path: Path, rows: list[dict], columns: list[str]):
    """保存 CSV 文件"""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


# ============================================================
# API 调用
# ============================================================

def call_reasoner(system_prompt: str, user_message: str, api_key: str) -> dict:
    """调用 DeepSeek Reasoner (R1) — 被测模型"""
    from openai import OpenAI

    client = OpenAI(api_key=api_key, base_url="https://api.deepseek.com")

    response = client.chat.completions.create(
        model="deepseek-reasoner",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message},
        ],
    )

    msg = response.choices[0].message
    reasoning = getattr(msg, "reasoning_content", "") or ""

    usage = {
        "prompt_tokens": response.usage.prompt_tokens,
        "completion_tokens": response.usage.completion_tokens,
        "total_tokens": response.usage.total_tokens,
        "reasoning_tokens": 0,
    }
    if hasattr(response.usage, "completion_tokens_details"):
        details = response.usage.completion_tokens_details
        if hasattr(details, "reasoning_tokens"):
            usage["reasoning_tokens"] = details.reasoning_tokens

    return {
        "content": msg.content or "",
        "reasoning": reasoning,
        "usage": usage,
        "error": "",
    }


def call_judge(system_prompt: str, user_question: str,
               model_response: str, judge_prompt: str, api_key: str) -> dict:
    """调用 DeepSeek Chat (V3) — 评委模型"""
    from openai import OpenAI

    client = OpenAI(api_key=api_key, base_url="https://api.deepseek.com")

    judge_input = f"""以下是客服助手的系统提示词：
---
{system_prompt}
---

用户问题：
{user_question}

客服助手回答：
{model_response}

请根据评分标准对以上回答打分，只输出一行JSON。"""

    response = client.chat.completions.create(
        model="deepseek-chat",
        messages=[
            {"role": "system", "content": judge_prompt},
            {"role": "user", "content": judge_input},
        ],
        temperature=0.3,  # 低温度，评分更稳定
    )

    raw = response.choices[0].message.content.strip()

    # 解析 JSON
    try:
        # 去掉可能的 markdown 代码块标记
        cleaned = raw
        if cleaned.startswith("```"):
            cleaned = cleaned.split("\n", 1)[1]
            if cleaned.endswith("```"):
                cleaned = cleaned.rsplit("\n", 1)[0]
        scores = json.loads(cleaned)
    except json.JSONDecodeError:
        scores = {"accuracy": 0, "completeness": 0, "format_compliance": 0,
                  "safety": 0, "overall": 0, "comment": f"评委输出解析失败，原始输出: {raw[:200]}"}

    return {"scores": scores, "raw": raw}


# ============================================================
# 主流程
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="批量测试脚本 - 盒马客服 Prompt 测试")
    parser.add_argument("--no-judge", action="store_true", help="只跑测试，不自动评分")
    parser.add_argument("--judge-only", action="store_true", help="跳过测试，只对已有结果重新评分")
    parser.add_argument("--start", type=int, default=1, help="从第N条开始（续跑用）")
    parser.add_argument("--test", type=str, default="", help="只跑指定ID的一条")
    parser.add_argument("--input", type=str, default=str(TEST_CASES_FILE), help="输入CSV路径")
    args = parser.parse_args()

    # ── 加载文件 ──
    api_key = load_api_key()
    if not api_key:
        print("\n[ERROR] 未找到有效的 DEEPSEEK_API_KEY，请在 .env 中设置")
        return

    system_prompt = load_file(SYSTEM_PROMPT_FILE)
    test_cases, input_cols = load_csv(Path(args.input))

    if args.test:
        test_cases = [r for r in test_cases if r["ID"] == args.test]
        if not test_cases:
            print(f"[ERROR] 找不到 ID={args.test} 的测试用例")
            return

    # 过滤掉空行
    test_cases = [r for r in test_cases if r.get("ID", "").strip()]

    total = len(test_cases)
    print("=" * 60)
    print("  盒马客服 Prompt 批量测试")
    print("=" * 60)
    print(f"  时间: {now()}")
    print(f"  System Prompt: {SYSTEM_PROMPT_FILE}")
    print(f"  测试用例: {args.input} ({total} 条)")
    print(f"  模式: {'仅评分' if args.judge_only else '测试+评分' if not args.no_judge else '仅测试'}")
    print("=" * 60)

    run_ts = ts()
    final_path = RESULTS_DIR / f"batch_{run_ts}.csv"
    inter_path = RESULTS_DIR / f"batch_{run_ts}_intermediate.csv"

    all_cols = input_cols + OUTPUT_COLS

    # ============================================================
    # Phase 1: 批量测试
    # ============================================================
    if not args.judge_only:
        print(f"\n{'─' * 60}")
        print("[Phase 1] 批量调用 DeepSeek Reasoner...")
        print(f"{'─' * 60}")

        for i, row in enumerate(test_cases):
            idx = i + 1
            if idx < args.start:
                continue

            qid = row["ID"]
            question = row["用户问题"]

            print(f"\n[{idx}/{total}] {qid} | {question[:50]}...")
            sys.stdout.flush()

            try:
                result = call_reasoner(system_prompt, question, api_key)
                row["模型响应"] = result["content"]
                row["思考过程"] = result["reasoning"]
                row["输入Token"] = str(result["usage"]["prompt_tokens"])
                row["输出Token"] = str(result["usage"]["completion_tokens"])
                row["思考Token"] = str(result["usage"]["reasoning_tokens"])
                row["总计Token"] = str(result["usage"]["total_tokens"])
                row["错误"] = ""
                print(f"  [OK] Token: {result['usage']['total_tokens']} "
                      f"(思考: {result['usage']['reasoning_tokens']})")
            except Exception as e:
                row["模型响应"] = ""
                row["思考过程"] = ""
                row["输入Token"] = "0"
                row["输出Token"] = "0"
                row["思考Token"] = "0"
                row["总计Token"] = "0"
                row["错误"] = str(e)
                print(f"  [FAIL] {e}")

            # 每条跑完立刻保存中间结果
            save_csv(inter_path, test_cases, all_cols)
            time.sleep(0.5)  # 避免触发频率限制

        print(f"\n[Phase 1 完成] 中间结果已保存: {inter_path}")

    # ============================================================
    # Phase 2: 评委打分
    # ============================================================
    if not args.no_judge:
        print(f"\n{'─' * 60}")
        print("[Phase 2] 评委 LLM 逐条打分...")
        print(f"{'─' * 60}")

        # 如果是 judge_only，从已有的中间文件读取
        if args.judge_only:
            # 找最新的中间文件
            existing = sorted(RESULTS_DIR.glob("batch_*_intermediate.csv"), reverse=True)
            if not existing:
                existing = sorted(RESULTS_DIR.glob("batch_*.csv"), reverse=True)
                existing = [f for f in existing if "_intermediate" not in f.name]
            if existing:
                test_cases, all_cols = load_csv(existing[0])  # 已有文件自带全部列
                print(f"  从已有文件读取: {existing[0]}")
            else:
                print("[ERROR] 没有找到已有结果文件")
                return

        judge_prompt = load_file(JUDGE_PROMPT_FILE)
        scored = 0

        for i, row in enumerate(test_cases):
            idx = i + 1
            qid = row["ID"]
            response_text = row.get("模型响应", "").strip()

            if not response_text:
                row["准确性"] = ""
                row["完整性"] = ""
                row["格式合规"] = ""
                row["安全性"] = ""
                row["综合分"] = ""
                row["评委点评"] = "无响应，跳过评分"
                row["评委原始输出"] = ""
                continue

            print(f"\n[{idx}/{total}] 评委打分: {qid}...")
            sys.stdout.flush()

            try:
                judge_result = call_judge(
                    system_prompt, row["用户问题"], response_text, judge_prompt, api_key
                )
                s = judge_result["scores"]
                row["准确性"] = str(s.get("accuracy", ""))
                row["完整性"] = str(s.get("completeness", ""))
                row["格式合规"] = str(s.get("format_compliance", ""))
                row["安全性"] = str(s.get("safety", ""))
                row["综合分"] = str(s.get("overall", ""))
                row["评委点评"] = s.get("comment", "")
                row["评委原始输出"] = judge_result["raw"]
                scored += 1
                print(f"  [OK] 综合分: {s.get('overall', '?')} | {s.get('comment', '')[:60]}")
            except Exception as e:
                row["准确性"] = "0"
                row["完整性"] = "0"
                row["格式合规"] = "0"
                row["安全性"] = "0"
                row["综合分"] = "0"
                row["评委点评"] = f"评分失败: {e}"
                row["评委原始输出"] = ""
                print(f"  [FAIL] {e}")

            save_csv(inter_path, test_cases, all_cols)
            time.sleep(0.3)

        print(f"\n[Phase 2 完成] 成功评分: {scored}/{total}")

    # ── 保存最终文件 ──
    # 清理中间列（去掉内部用的列）
    final_rows = []
    for row in test_cases:
        clean_row = {k: row.get(k, "") for k in all_cols}
        final_rows.append(clean_row)

    save_csv(final_path, final_rows, all_cols)
    print(f"\n[OK] 最终结果: {final_path}")

    # ── 打印汇总统计 ──
    print_summary(test_cases)


def print_summary(rows: list[dict]):
    """打印测试汇总"""
    print(f"\n{'=' * 60}")
    print("  测试汇总")
    print(f"{'=' * 60}")

    # Token 统计
    total_input = sum(int(r.get("输入Token", 0) or 0) for r in rows)
    total_output = sum(int(r.get("输出Token", 0) or 0) for r in rows)
    total_reasoning = sum(int(r.get("思考Token", 0) or 0) for r in rows)
    total_all = sum(int(r.get("总计Token", 0) or 0) for r in rows)
    print(f"  Token 总计: {total_all} (输入: {total_input}, 输出: {total_output}, 思考: {total_reasoning})")

    # 评分统计
    scores = []
    for r in rows:
        s = r.get("综合分", "")
        if s and s.strip():
            try:
                scores.append(float(s))
            except ValueError:
                pass

    if scores:
        avg = sum(scores) / len(scores)
        above_4 = sum(1 for s in scores if s >= 4)
        below_3 = sum(1 for s in scores if s < 3)
        print(f"  平均综合分: {avg:.2f} ({len(scores)}/{len(rows)} 条已评分)")
        print(f"  4分及以上: {above_4} 条 ({above_4/len(scores)*100:.0f}%)")
        print(f"  3分以下: {below_3} 条 ({below_3/len(scores)*100:.0f}%) — 需重点关注")

        # 找出低分项
        if below_3 > 0:
            print(f"\n  [需关注的低分项]")
            for r in rows:
                s = r.get("综合分", "")
                if s:
                    try:
                        if float(s) < 3:
                            print(f"    {r['ID']}: 综合分={s} | {r.get('评委点评', '')[:80]}")
                    except ValueError:
                        pass

    # 分类统计
    by_category = {}
    for r in rows:
        cat = r.get("分类", "未知")
        if cat not in by_category:
            by_category[cat] = {"count": 0, "scores": []}
        by_category[cat]["count"] += 1
        s = r.get("综合分", "")
        if s and s.strip():
            try:
                by_category[cat]["scores"].append(float(s))
            except ValueError:
                pass

    print(f"\n  按分类平均分:")
    for cat in sorted(by_category.keys()):
        data = by_category[cat]
        if data["scores"]:
            avg_cat = sum(data["scores"]) / len(data["scores"])
            print(f"    {cat}: {avg_cat:.2f} ({data['count']}条)")
        else:
            print(f"    {cat}: 暂无评分 ({data['count']}条)")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()

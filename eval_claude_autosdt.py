import os
import re
import json
import time
import argparse
import subprocess
import hashlib
import sys
from typing import List, Dict, Any, Optional, Tuple

try:
    import anthropic  # type: ignore
except Exception:
    anthropic = None

try:
    from tqdm import tqdm  # type: ignore
except Exception:
    tqdm = None

MODEL_ALIAS = {
    "claude-code": "claude-sonnet-4-5-20250929",
}

DEFAULT_MODEL = MODEL_ALIAS["claude-code"]


def extract_code_blocks(text: str) -> List[Tuple[str, Optional[str]]]:
    """
    Extract code blocks from text. Returns list of tuples: (code, language_label or None).
    """
    blocks: List[Tuple[str, Optional[str]]] = []
    # Match ```lang\n...\n``` or ```\n...\n```
    pattern = re.compile(r"```([a-zA-Z0-9_-]+)?\n(.*?)```", re.DOTALL)
    for m in pattern.finditer(text):
        lang = m.group(1)
        code = m.group(2).strip()
        blocks.append((code, lang.strip() if lang else None))
    return blocks


def normalize_code_fence(text: str) -> str:
    """Remove surrounding triple backticks and leading labels."""
    # Remove leading and trailing code fences
    text = re.sub(r"^```[a-zA-Z0-9_-]*\n", "", text)
    text = re.sub(r"\n```$", "", text)
    return text.strip()


class ClaudeEngine:
    def __init__(self, llm_engine_name: str, api_key: Optional[str] = None, base_url: Optional[str] = None):
        if llm_engine_name in MODEL_ALIAS:
            llm_engine_name = MODEL_ALIAS[llm_engine_name]
        self.model = llm_engine_name
        # Prefer explicit args, fallback to env vars
        api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        base_url = base_url or os.environ.get("ANTHROPIC_API_BASE_URL")
        if not api_key:
            raise ValueError("没有检测到 ANTHROPIC_API_KEY 环境变量，请先设置它。")
        if anthropic is None:
            raise RuntimeError("anthropic 包未安装，请先 `pip install anthropic`")
        self.client = anthropic.Anthropic(api_key=api_key, base_url=base_url)

    def respond(self, user_prompt: str, temperature: float = 0.1, max_tokens: int = 4096) -> str:
        """调用 Anthropic Messages API 获取回复文本。"""
        try:
            resp = self.client.messages.create(
                model=self.model,
                max_tokens=max_tokens,
                temperature=temperature,
                messages=[{"role": "user", "content": user_prompt}],
            )
            return resp.content[0].text if resp and resp.content else ""
        except Exception as e:
            print(f"Claude API 调用出错: {e}")
            return ""


def build_prompt(instruction: str, user_input: str) -> str:
    guidance = (
        "请根据以下指令和用户请求，直接给出完整的 Python 程序。"
        "请将程序包裹在三引号代码块中，并指定语言为 python。"
        "不要输出解释或额外文字，只输出代码块。"
    )
    return f"{instruction}\n\n用户请求:\n{user_input}\n\n{guidance}"


def sequence_match_ratio(a: str, b: str) -> float:
    try:
        from difflib import SequenceMatcher
        return SequenceMatcher(None, a, b).ratio()
    except Exception:
        return 0.0


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def load_autosdt(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_text(path: str, text: str) -> None:
    ensure_dir(os.path.dirname(path))
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def _safe_run_python(code_path: str, workdir: str, timeout: int = 60) -> Tuple[int, str, str]:
    """Run a Python script in a subprocess, capture return code, stdout, stderr."""
    try:
        res = subprocess.run(
            [sys.executable, code_path],
            cwd=workdir,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout,
            text=True,
        )
        return res.returncode, res.stdout, res.stderr
    except subprocess.TimeoutExpired as e:
        return -2, e.stdout or "", f"TimeoutExpired: {e}"
    except Exception as e:
        return -1, "", f"Exception: {e}"


def file_hash(path: str) -> str:
    try:
        with open(path, "rb") as f:
            return hashlib.md5(f.read()).hexdigest()
    except Exception:
        return ""


def evaluate(
    dataset_path: str,
    output_dir: str,
    model_name: str = DEFAULT_MODEL,
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    temperature: float = 0.1,
    max_items: Optional[int] = None,
    discipline_filter: Optional[List[str]] = None,
    dry_run: bool = False,
    sleep_secs: float = 0.5,
) -> str:
    """
    核心评测流程：加载数据集，调用 Claude 生成代码，保存结果与指标。
    返回结果 CSV 的路径。
    """
    data = load_autosdt(dataset_path)
    if discipline_filter:
        data = [d for d in data if d.get("discipline") in set(discipline_filter)]
    if max_items is not None:
        data = data[:max_items]

    ensure_dir(output_dir)
    gen_dir = os.path.join(output_dir, "generated")
    ensure_dir(gen_dir)
    ref_dir = os.path.join(output_dir, "reference")
    ensure_dir(ref_dir)

    results_csv = os.path.join(output_dir, "claude_code_results.csv")

    engine = None
    if not dry_run:
        engine = ClaudeEngine(model_name, api_key=api_key, base_url=base_url)

    # CSV header
    header = (
        "index,discipline,has_code_block,first_block_lang,gen_chars,ref_chars,match_ratio,gen_code_path,prompt_chars,gen_rc,ref_rc,out_match,produced_files_match\n"
    )
    with open(results_csv, "w", encoding="utf-8") as fcsv:
        fcsv.write(header)
        iterator = data
        if tqdm is not None:
            iterator = tqdm(iterator, desc="Evaluating", unit="item")
        for idx, item in enumerate(iterator):
            instruction = item.get("instruction", "")
            user_input = item.get("input", "")
            ref_output = item.get("output", "")
            discipline = item.get("discipline", "")

            prompt = build_prompt(instruction, user_input)
            gen_text = ""
            if dry_run:
                # In dry-run, just save the prompt for inspection
                gen_text = ""
            else:
                gen_text = engine.respond(prompt, temperature=temperature)
                time.sleep(sleep_secs)

            # Extract code blocks from both generated and reference
            gen_blocks = extract_code_blocks(gen_text) if gen_text else []
            ref_blocks = extract_code_blocks(ref_output) if ref_output else []

            has_block = 1 if gen_blocks else 0
            first_lang = gen_blocks[0][1] if gen_blocks else ""

            # Choose first block as primary code
            gen_code = gen_blocks[0][0] if gen_blocks else gen_text
            ref_code = ref_blocks[0][0] if ref_blocks else normalize_code_fence(ref_output)

            gen_chars = len(gen_code or "")
            ref_chars = len(ref_code or "")
            match_ratio = sequence_match_ratio(gen_code or "", ref_code or "") if (gen_code and ref_code) else 0.0

            # Save generated and reference code
            gen_code_path = os.path.join(gen_dir, f"item_{idx:05d}.py")
            ref_code_path = os.path.join(ref_dir, f"item_{idx:05d}_ref.py")
            save_text(gen_code_path, gen_code or "")
            save_text(ref_code_path, ref_code or "")

            # Execute both codes in isolated working dirs
            run_base = os.path.join(output_dir, "runs")
            ensure_dir(run_base)
            run_gen_dir = os.path.join(run_base, f"item_{idx:05d}_gen")
            run_ref_dir = os.path.join(run_base, f"item_{idx:05d}_ref")
            ensure_dir(run_gen_dir)
            ensure_dir(run_ref_dir)

            gen_rc, gen_out, gen_err = _safe_run_python(gen_code_path, workdir=run_gen_dir)
            ref_rc, ref_out, ref_err = _safe_run_python(ref_code_path, workdir=run_ref_dir)

            # Compare standard outputs and produced files (simple hashes)
            out_match = 1 if (gen_out.strip() == ref_out.strip() and gen_rc == 0 and ref_rc == 0) else 0

            produced_files_match = 0
            try:
                # Compare files in each workdir by name and content hash
                gen_files = sorted([p for p in os.listdir(run_gen_dir) if os.path.isfile(os.path.join(run_gen_dir, p))])
                ref_files = sorted([p for p in os.listdir(run_ref_dir) if os.path.isfile(os.path.join(run_ref_dir, p))])
                if gen_files and ref_files and gen_files == ref_files:
                    hashes_equal = all(
                        file_hash(os.path.join(run_gen_dir, p)) == file_hash(os.path.join(run_ref_dir, p))
                        for p in gen_files
                    )
                    produced_files_match = 1 if hashes_equal else 0
                elif not gen_files and not ref_files:
                    produced_files_match = 1  # neither produced files
            except Exception:
                produced_files_match = 0

            # Write CSV line with execution metrics
            fcsv.write(
                f"{idx},{discipline},{has_block},{first_lang},{gen_chars},{ref_chars},{match_ratio:.4f},{gen_code_path},{len(prompt)}" \
                f",{gen_rc},{ref_rc},{out_match},{produced_files_match}\n"
            )

    return results_csv


def main():
    parser = argparse.ArgumentParser(description="Evaluate claude-code on AutoSDT-5K dataset")
    parser.add_argument("--dataset", default="AutoSDT_5k.json", help="Path to AutoSDT-5K JSON file")
    parser.add_argument("--outdir", default="pred_results/claude_code_eval", help="Output directory")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Model name or alias")
    parser.add_argument("--api_key", default=None, help="Anthropic API key (overrides env)")
    parser.add_argument("--base_url", default=None, help="Anthropic API base URL (overrides env)")
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--max_items", type=int, default=None, help="Limit number of items for evaluation")
    parser.add_argument("--discipline", nargs="*", default=None, help="Filter by disciplines (e.g., chemistry geography)")
    parser.add_argument("--dry_run", action="store_true", help="Don't call API, just run pipeline")
    parser.add_argument("--sleep", type=float, default=0.5, help="Sleep seconds between API calls")

    args = parser.parse_args()

    # Propagate env if provided via CLI
    if args.api_key:
        os.environ["ANTHROPIC_API_KEY"] = args.api_key
    if args.base_url:
        os.environ["ANTHROPIC_API_BASE_URL"] = args.base_url

    results_csv = evaluate(
        dataset_path=args.dataset,
        output_dir=args.outdir,
        model_name=args.model,
        api_key=args.api_key,
        base_url=args.base_url,
        temperature=args.temperature,
        max_items=args.max_items,
        discipline_filter=args.discipline,
        dry_run=args.dry_run,
        sleep_secs=args.sleep,
    )

    print(f"结果已保存到: {results_csv}")


if __name__ == "__main__":
    main()

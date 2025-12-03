import os
import time
from typing import List, Dict, Any, Optional

try:
    from tqdm import tqdm  # type: ignore
except Exception:
    tqdm = None

from .anthropic_client import ClaudeEngine, DEFAULT_MODEL
from .prompting import build_prompt
from .utils import (
    ensure_dir,
    load_autosdt,
    save_text,
    extract_code_blocks,
    normalize_code_fence,
    sequence_match_ratio,
    _safe_run_python,
    file_hash,
)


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
                gen_text = ""
            else:
                gen_text = engine.respond(prompt, temperature=temperature)
                time.sleep(sleep_secs)

            gen_blocks = extract_code_blocks(gen_text) if gen_text else []
            ref_blocks = extract_code_blocks(ref_output) if ref_output else []

            has_block = 1 if gen_blocks else 0
            first_lang = gen_blocks[0][1] if gen_blocks else ""

            gen_code = gen_blocks[0][0] if gen_blocks else gen_text
            ref_code = ref_blocks[0][0] if ref_blocks else normalize_code_fence(ref_output)

            gen_chars = len(gen_code or "")
            ref_chars = len(ref_code or "")
            match_ratio = sequence_match_ratio(gen_code or "", ref_code or "") if (gen_code and ref_code) else 0.0

            gen_code_path = os.path.join(gen_dir, f"item_{idx:05d}.py")
            ref_code_path = os.path.join(ref_dir, f"item_{idx:05d}_ref.py")
            save_text(gen_code_path, gen_code or "")
            save_text(ref_code_path, ref_code or "")

            run_base = os.path.join(output_dir, "runs")
            ensure_dir(run_base)
            run_gen_dir = os.path.join(run_base, f"item_{idx:05d}_gen")
            run_ref_dir = os.path.join(run_base, f"item_{idx:05d}_ref")
            ensure_dir(run_gen_dir)
            ensure_dir(run_ref_dir)

            gen_rc, gen_out, gen_err = _safe_run_python(gen_code_path, workdir=run_gen_dir)
            ref_rc, ref_out, ref_err = _safe_run_python(ref_code_path, workdir=run_ref_dir)

            out_match = 1 if (gen_out.strip() == ref_out.strip() and gen_rc == 0 and ref_rc == 0) else 0

            produced_files_match = 0
            try:
                gen_files = sorted([p for p in os.listdir(run_gen_dir) if os.path.isfile(os.path.join(run_gen_dir, p))])
                ref_files = sorted([p for p in os.listdir(run_ref_dir) if os.path.isfile(os.path.join(run_ref_dir, p))])
                if gen_files and ref_files and gen_files == ref_files:
                    hashes_equal = all(
                        file_hash(os.path.join(run_gen_dir, p)) == file_hash(os.path.join(run_ref_dir, p))
                        for p in gen_files
                    )
                    produced_files_match = 1 if hashes_equal else 0
                elif not gen_files and not ref_files:
                    produced_files_match = 1
            except Exception:
                produced_files_match = 0

            fcsv.write(
                f"{idx},{discipline},{has_block},{first_lang},{gen_chars},{ref_chars},{match_ratio:.4f},{gen_code_path},{len(prompt)},{gen_rc},{ref_rc},{out_match},{produced_files_match}\n"
            )

    return results_csv

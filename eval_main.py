import os
import argparse
from autosdt_eval.evaluator import evaluate
from autosdt_eval.anthropic_client import DEFAULT_MODEL


def main():
    # 创建命令行参数解析器，description 用中文说明脚本功能，可以通过 --help 查看
    parser = argparse.ArgumentParser(description="Evaluate claude-code on AutoSDT-5K dataset")
    # 解析命令行参数
    parser.add_argument("--dataset", default="AutoSDT_5k.json", help="Path to AutoSDT-5K JSON file")
    parser.add_argument("--outdir", default="pred_results/claude_code_eval", help="Output directory")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Model name or alias")
    parser.add_argument("--api_key", default="sk-30mhdqszsfPqAV0uDaDl4Bz6V8Cq0JasFGNjS8oK9w9v8jkn", help="Anthropic API key (overrides env)")
    parser.add_argument("--base_url", default="https://api.wenwen-ai.com", help="Anthropic API base URL (overrides env)")
    # Temperature越低，输出越确定
    parser.add_argument("--temperature", type=float, default=0.2)
    # max_items 用于限制评测题目数量，默认不限制
    parser.add_argument("--max_items", type=int, default=None, help="Limit number of items for evaluation")
    # discipline 用于按学科过滤题目，默认不过滤
    parser.add_argument("--discipline", nargs="*", default=None, help="Filter by disciplines (e.g., chemistry geography)")
    parser.add_argument("--sleep", type=float, default=0.5, help="Sleep seconds between API calls")

    args = parser.parse_args()

    # 设置环境变量以供 Anthropic 客户端使用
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
        sleep_secs=args.sleep,
    )

    print(f"结果已保存到: {results_csv}")


if __name__ == "__main__":
    main()

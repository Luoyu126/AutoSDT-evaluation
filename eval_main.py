import os
import argparse
from autosdt_eval.evaluator import evaluate
from autosdt_eval.anthropic_client import DEFAULT_MODEL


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

# AutoSDT-evaluation

本仓库包含 AutoSDT-5K 数据集（AutoSDT_5k.json）以及针对 Claude Code（claude-sonnet-4-5-20250929）在该数据集上的评测脚本。

## 仓库结构
- AutoSDT_5k.json：主数据集文件，共 5148 条样本。
- eval_main.py：评测入口脚本（命令行参数解析，调用核心评测流程）。
- autosdt_eval/：模块化评测代码包
  - anthropic_client.py：Anthropic API 客户端封装
  - prompting.py：提示词构建
  - utils.py：通用工具（IO、代码块抽取、执行与哈希比较等）
  - evaluator.py：核心评测循环（加载数据、调用模型、保存代码、执行比较、写入结果）
- test.py：数据读取示例。
- .gitignore：忽略 pred_results、__pycache__ 等。

## 数据集格式
AutoSDT_5K 每条样本为一个字典，主要字段如下：
- instruction：角色与任务指令，通常要求以 Python 代码块输出完整程序。
- input：用户请求的具体任务描述。
- output：参考答案（通常是用三引号包裹的完整 Python 程序）。
- discipline：学科标签（如 chemistry、bioinformatics、geography 等）。
- source_file_url、repository_url、license：来源与许可信息。

多数参考答案 output 是完整可运行的脚本，但很多包含命令行参数（argparse）。

## 评测脚本逻辑（eval_claude_autosdt.py）

### 目标
- 对每条样本：用 instruction + input 构建提示词，调用 Claude API 生成代码；
- 抽取并保存模型生成代码与参考答案代码；
- 分别执行两段代码，在隔离目录中比较标准输出和产出文件，形成正确性指标；
- 输出一个结果 CSV（含基础相似度与执行比较指标）。

### 关键流程
1. 加载数据集
   - load_autosdt(path)：读取 AutoSDT_5k.json 为列表。
2. 构建提示词
   - build_prompt(instruction, input)：在原始 instruction 与 input 后，追加约束“仅输出一个 python 代码块”。
3. 调用模型
   - ClaudeEngine.respond(user_prompt, temperature, max_tokens)：调用 Anthropics Messages API 返回文本。
   - 模型名支持别名："claude-code" → "claude-sonnet-4-5-20250929"。
4. 抽取与保存代码
   - extract_code_blocks(text)：用正则匹配 ```python\n...\n``` 形式，取第一个代码块作为主代码。
   - 保存路径：
     - 生成代码：pred_results/<outdir>/generated/item_XXXXX.py
     - 参考代码：pred_results/<outdir>/reference/item_XXXXX_ref.py
5. 执行比较（正确性）
   - 在 pred_results/<outdir>/runs/item_XXXXX_gen 与 item_XXXXX_ref 两个独立目录中分别执行。
   - _safe_run_python(code_path, workdir, timeout)：子进程运行，收集 return code、stdout、stderr。
   - 输出比较：
     - out_match：两侧 return code 均为 0 且 stdout 完全一致 → 1，否则 0。
   - 文件产物比较：
     - 列举各自运行目录内的文件，文件名完全一致且 MD5 哈希逐一相同 → produced_files_match=1；
     - 若两侧都不产生文件也记为 1；否则为 0。
6. 度量与记录
   - 文本相似度：difflib.SequenceMatcher.ratio（生成代码与参考代码的粗略相似度）。
   - CSV 字段：
     - index, discipline, has_code_block, first_block_lang, gen_chars, ref_chars, match_ratio,
       gen_code_path, prompt_chars, gen_rc, ref_rc, out_match, produced_files_match。

### 命令行参数
- --dataset：数据集路径（默认 AutoSDT_5k.json）
- --outdir：输出目录（默认 pred_results/claude_code_eval）
- --model：模型名或别名（默认 claude-code）
- --api_key：Anthropic API Key（覆盖环境变量）
- --base_url：Anthropic API Base URL（覆盖环境变量）
- --temperature：采样温度（默认 0.1）
- --max_items：限制评测条数（默认全部）
- --discipline：按学科过滤（可多值）
- --dry_run：不调 API，仅跑管线（保存空代码）
- --sleep：调用间隔秒数（默认 0.5）

### 环境变量
- ANTHROPIC_API_KEY：你的 API key。
- ANTHROPIC_API_BASE_URL：你的 API base URL（本项目使用 https://api.wenwen-ai.com）。

### 依赖
- anthropic（API 调用）
- tqdm（进度条，可选）
- 其他数据科学包（numpy、pandas、matplotlib、scikit-learn、seaborn），仅用于参考代码可能的运行依赖，评测逻辑本身不强依赖。

安装示例：
```
pip install anthropic tqdm
```

## 使用示例

### 干跑（不调 API，仅测试流程）
```
python eval_claude_autosdt.py --dataset AutoSDT_5k.json --outdir pred_results/claude_eval_dry --dry_run --max_items 5
```

### 小批量真调（10 条）
```
export ANTHROPIC_API_KEY='你的key'
export ANTHROPIC_API_BASE_URL='https://api.wenwen-ai.com'
python eval_claude_autosdt.py --dataset AutoSDT_5k.json --outdir pred_results/claude_eval_run --max_items 10 --sleep 0.6 --temperature 0.1 --model claude-code
```

### 学科过滤（仅 chemistry）
```
python eval_claude_autosdt.py --dataset AutoSDT_5k.json --outdir pred_results/claude_eval_chem --max_items 50 --discipline chemistry
```

## 评测输出
- 结果 CSV：pred_results/<outdir>/claude_code_results.csv
- 生成代码：pred_results/<outdir>/generated/item_XXXXX.py
- 参考代码：pred_results/<outdir>/reference/item_XXXXX_ref.py
- 运行目录：pred_results/<outdir>/runs/item_XXXXX_gen 与 item_XXXXX_ref

## 已知限制与注意
- 参考答案代码中大量脚本依赖命令行参数（argparse）。若直接运行不提供参数，将以 return code 2 退出，导致 out_match=0 且通常不产生文件。这不是模型或环境错误，而是脚本的用法约束。
- 若需严格的可执行正确性评测，建议：
  - 跳过需要命令行参数的样本，优先评测“可直接运行”的样本；
  - 或为特定任务类型设计参数注入规则（工程量较大、需针对每类任务定制）。
- 超时控制默认 60 秒，可在 _safe_run_python 中调整。
- 文件产物比较仅针对运行目录下的文件；若脚本写入了仓库其他位置，当前比较不会捕获。

## 后续计划（可选）
- 自动检测 argparse 等 CLI 依赖并标记/跳过。
- 为常见任务类型（如生成 CSV/PNG）增加专用验证器，提升正确性评估精度。
- 可选地在沙箱或虚拟环境中执行，进一步降低副作用。

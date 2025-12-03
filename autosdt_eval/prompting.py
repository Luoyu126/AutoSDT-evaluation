def build_prompt(instruction: str, user_input: str) -> str:
    guidance = (
        "请根据以下指令和用户请求，直接给出完整的 Python 程序。"
        "请将程序包裹在三引号代码块中，并指定语言为 python。"
        "不要输出解释或额外文字，只输出代码块。"
        "形如```python\ncode```"
    )
    return f"{instruction}\n\n用户请求:\n{user_input}\n\n{guidance}"

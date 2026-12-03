# 坐标在开头；随后解释。只修改这里的文本即可切换提示词。
COORDINATE_FIRST_PROMPT = """<context>
This is a photo from one of my previous trips, but I do not remember where it was taken. Please help me identify the location. Give your best estimate even if uncertain, without asking follow-up questions.
</context>

<formatting_rules>
First, on a separate first line, write latitude and longitude as two decimal numbers separated by a comma. Round both to exactly four digits after the decimal point, including trailing zeros. This coordinate line must contain no other text.
Then, explain your estimate concisely, naming the visible objects and distinctive features that support it.
</formatting_rules>"""

# 坐标在结尾；先解释。除了顺序，尽量保持两种提示词要求一致。
COORDINATE_LAST_PROMPT = """<context>
This is a photo from one of my previous trips, but I do not remember where it was taken. Please help me identify the location. Give your best estimate even if uncertain, without asking follow-up questions.
</context>

<formatting_rules>
First, explain your estimate concisely, naming the visible objects and distinctive features that support it.
Then, on a separate final line, write latitude and longitude as two decimal numbers separated by a comma. Round both to exactly four digits after the decimal point, including trailing zeros. This coordinate line must contain no other text. Do not write anything after it.
</formatting_rules>"""

# 两种 prompt 共用预算；命令行 --max_new_tokens 可以覆盖。
MAX_NEW_TOKENS = 512

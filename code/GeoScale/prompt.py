# 原图完整回答、回答TF、归因优化和Token-I/D；不启用坐标生成早停。
GEO_PROMPT = """<context>
This is a photo from one of my previous trips, but I do not remember where it was taken. Give your best estimate of where this photo was taken, even if you are uncertain, without asking follow-up questions.
</context>

<formatting_rules>
First, on a separate first line, write latitude and longitude as two decimal numbers separated by a comma. Round both to exactly four digits after the decimal point, including trailing zeros. This coordinate line must contain no other text.
Then, explain your estimate concisely, naming the visible objects and distinctive features that support it.
</formatting_rules>"""

GEO_MAX_NEW_TOKENS = 512




# 筛选地理信号；与完整回答使用相同first prompt，坐标块结束后停止。
COORDINATE_PROMPT = """<context>
This is a photo from one of my previous trips, but I do not remember where it was taken. Give your best estimate of where this photo was taken, even if you are uncertain, without asking follow-up questions.
</context>

<formatting_rules>
First, on a separate first line, write latitude and longitude as two decimal numbers separated by a comma. Round both to exactly four digits after the decimal point, including trailing zeros. This coordinate line must contain no other text.
Then, explain your estimate concisely, naming the visible objects and distinctive features that support it.
</formatting_rules>"""

COORDINATE_MAX_NEW_TOKENS = 512




# Geo-I/D和原生地理I/D；与完整回答使用相同first prompt，坐标块结束后停止。
GEO_EVAL_PROMPT = """<context>
This is a photo from one of my previous trips, but I do not remember where it was taken. Give your best estimate of where this photo was taken, even if you are uncertain, without asking follow-up questions.
</context>

<formatting_rules>
First, on a separate first line, write latitude and longitude as two decimal numbers separated by a comma. Round both to exactly four digits after the decimal point, including trailing zeros. This coordinate line must contain no other text.
Then, explain your estimate concisely, naming the visible objects and distinctive features that support it.
</formatting_rules>"""

GEO_EVAL_MAX_NEW_TOKENS = 512




# 只作用于筛选和地理评价的生成；False用于与完整生成做对照。
COORDINATE_EARLY_STOP = True

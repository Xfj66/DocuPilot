"""Pytest 级隔离：单元测试一律离线确定性运行，不读取 .env 中的真实 LLM Key。

环境变量优先级高于 .env 文件，因此这里清空后即便本地 .env 配了真实 Key，
测试也不会发起真实大模型请求（保证快速、可复现、零成本）。
"""

import os

os.environ["LLM_API_KEY"] = ""

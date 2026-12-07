"""E：查核代理（公開介面，簽名不可改）。
只能使用 tools 參數裡的工具；不得 import module_a_corpus、module_b_rules、module_d_exec、module_f_graph。"""
from common.contracts import CheckOutput, CheckView


def run_checker(view: CheckView, tools: dict) -> CheckOutput:
    raise NotImplementedError

"""D：執行代理（公開介面，簽名不可改）。
只能使用 tools 參數裡的工具；不得 import module_a_corpus、module_b_rules、module_e_check、module_f_graph。"""
from common.contracts import ExecOutput, ExecView


def run_executor(view: ExecView, tools: dict) -> ExecOutput:
    raise NotImplementedError

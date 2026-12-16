"""依模組代號載入正式或假實作。"""

from importlib import import_module
from types import ModuleType


_MODULE_PATHS = {
    "A": "module_a_corpus.retriever",
    "B": "module_b_rules.tools",
    "C": "module_c_io.preprocess",
    "D": "module_d_exec.executor",
    "E": "module_e_check.checker",
}


def load_modules(use_fakes: set[str] | None = None) -> dict[str, ModuleType]:
    """載入 A～E，指定的代號使用共用假實作。"""
    fake_codes = set() if use_fakes is None else use_fakes
    unknown = fake_codes - _MODULE_PATHS.keys()
    if unknown:
        raise ValueError(f"未知的模組代號：{', '.join(sorted(unknown))}")
    return {
        code: import_module("stubs.fakes" if code in fake_codes else path)
        for code, path in _MODULE_PATHS.items()
    }

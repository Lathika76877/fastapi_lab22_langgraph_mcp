import pytest
from app.agentic_tools import _safe_eval_arithmetic, build_agentic_toolset


def test_safe_arithmetic_valid():
    assert _safe_eval_arithmetic("(1250 * 4) + 500") == 5500.0
    assert _safe_eval_arithmetic("100 / 4 - 5") == 20.0


def test_safe_arithmetic_rejects_unsafe_ast():
    with pytest.raises(ValueError):
        _safe_eval_arithmetic("__import__('os').system('echo hacked')")


def test_finance_calculator_roi_and_cagr():
    tools = {t.name: t for t in build_agentic_toolset(db=None)}
    calc = tools["finance_calculator"]

    roi_out = calc.invoke({"operation": "roi", "initial_value": 45000, "final_value": 72000})
    assert "60.0%" in roi_out

    cagr_out = calc.invoke({"operation": "cagr", "initial_value": 10000, "final_value": 14641, "periods": 4})
    assert "10.0%" in cagr_out

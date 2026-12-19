"""Unit tests for v1.4 LLMClient thinking-mode toggle and <think> tag safe stripping."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from src.agent.llm_client import LLMClient, strip_think_tags
from src.core.security import PrivacyMode


def test_strip_think_tags_closed_and_unclosed() -> None:
    cleaned, stripped, n_chars = strip_think_tags('<think>\n内部推理\n</think>\n{"ok": true}')
    assert stripped is True
    assert n_chars > 0
    assert cleaned == '{"ok": true}'

    cleaned2, stripped2, n_chars2 = strip_think_tags("结果如下 <think>未闭合的截断推理内容")
    assert stripped2 is True
    assert n_chars2 > 0
    assert cleaned2 == "结果如下"

    cleaned3, stripped3, n_chars3 = strip_think_tags("无思考标签正文")
    assert stripped3 is False
    assert n_chars3 == 0
    assert cleaned3 == "无思考标签正文"


def test_qwen3_api_forwards_enable_thinking_and_strips_think(monkeypatch) -> None:
    monkeypatch.setenv("SILICONFLOW_API_KEY", "dummy-key")
    client = LLMClient(profile_name="qwen3_14b_api", privacy_mode=PrivacyMode.HYBRID_DEV)
    assert client.supports_thinking is True
    assert client.default_thinking is False

    captured_payloads: list[dict] = []

    def _fake_post(url: str, headers=None, json=None):
        captured_payloads.append(json)
        resp = MagicMock()
        resp.raise_for_status.return_value = None
        resp.json.return_value = {
            "choices": [{"message": {"content": '<think>先检查约束</think>\n{"plan": "ok"}'}}]
        }
        return resp

    with patch("src.agent.llm_client.httpx.Client") as mock_cls:
        mock_cls.return_value.__enter__.return_value.post.side_effect = _fake_post
        r_fast = client.chat(system_prompt="sys", user_prompt="usr", json_mode=True)
        r_think = client.chat(system_prompt="sys", user_prompt="usr", enable_thinking=True)

    assert captured_payloads[0]["enable_thinking"] is False
    assert captured_payloads[1]["enable_thinking"] is True
    assert r_fast["ok"] is True
    assert r_fast["content"] == '{"plan": "ok"}'
    assert r_fast["thinking_enabled"] is False
    assert r_fast["thinking_stripped"] is True
    assert r_think["thinking_enabled"] is True


def test_empty_content_after_think_strip_triggers_failure(monkeypatch) -> None:
    monkeypatch.setenv("SILICONFLOW_API_KEY", "dummy-key")
    client = LLMClient(profile_name="qwen3_14b_api", privacy_mode=PrivacyMode.HYBRID_DEV)

    def _fake_post(url: str, headers=None, json=None):
        resp = MagicMock()
        resp.raise_for_status.return_value = None
        resp.json.return_value = {"choices": [{"message": {"content": "<think>only thoughts</think>"}}]}
        return resp

    with patch("src.agent.llm_client.httpx.Client") as mock_cls:
        mock_cls.return_value.__enter__.return_value.post.side_effect = _fake_post
        res = client.chat(system_prompt="sys", user_prompt="usr", enable_thinking=True)

    assert res["ok"] is False
    assert res["error"] == "empty_content_after_think_strip"
    assert res["thinking_stripped"] is True


def test_non_thinking_profile_omits_enable_thinking(monkeypatch) -> None:
    monkeypatch.setenv("SILICONFLOW_API_KEY", "dummy-key")
    client = LLMClient(profile_name="qwen25_14b_api", privacy_mode=PrivacyMode.HYBRID_DEV)
    assert client.supports_thinking is False

    captured_payloads: list[dict] = []

    def _fake_post(url: str, headers=None, json=None):
        captured_payloads.append(json)
        resp = MagicMock()
        resp.raise_for_status.return_value = None
        resp.json.return_value = {"choices": [{"message": {"content": "ok"}}]}
        return resp

    with patch("src.agent.llm_client.httpx.Client") as mock_cls:
        mock_cls.return_value.__enter__.return_value.post.side_effect = _fake_post
        res = client.chat(system_prompt="sys", user_prompt="usr", enable_thinking=True)

    assert "enable_thinking" not in captured_payloads[0]
    assert res["thinking_enabled"] is False

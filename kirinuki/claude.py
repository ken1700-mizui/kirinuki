from __future__ import annotations

import base64
from typing import TypeVar

import anthropic
from pydantic import BaseModel, ValidationError

from .models import UserError

MODEL = "claude-opus-5-6"
PRICE_IN, PRICE_OUT = 4 / 1e6, 20 / 1e6  # ドル。目安の表示用
T = TypeVar("T", bound=BaseModel)


def picture(jpeg: bytes) -> dict:
    return {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": base64.b64encode(jpeg).decode()}}


def ask(api_key: str, system: str, prompt: str | list[dict], shape: type[T]) -> tuple[T, float]:
    """決まった形の答えと、おおよその料金（ドル）を返す。形がくずれたときは1回だけ聞き直す。"""
    cost = 0.0
    try:
        client = anthropic.Anthropic(api_key=api_key) if api_key else anthropic.Anthropic()
        for _ in range(2):
            with client.beta.messages.stream(
                model=MODEL, max_tokens=64000, system=system,
                messages=[{"role": "user", "content": prompt}],
                output_config={"effort": "high", "format": {"type": "json_schema", "schema": anthropic.transform_schema(shape)}},
                betas=["server-side-fallback-2026-07-01"], fallbacks="default",
            ) as stream:
                reply = stream.get_final_message()
            cost += reply.usage.input_tokens * PRICE_IN + reply.usage.output_tokens * PRICE_OUT
            if reply.stop_reason == "refusal":
                raise UserError("AIがこの内容の処理を断りました。別の動画で試してください。")
            if reply.stop_reason != "end_turn":
                continue
            # 途中で別のモデルに引き継がれると、答えが分かれて届くことがある
            texts = [b.text for b in reply.content if b.type == "text"]
            for text in ("".join(texts), *texts[-1:]):
                try:
                    return shape.model_validate_json(text), cost
                except ValidationError:
                    pass
    except anthropic.AuthenticationError as e:
        raise UserError("ClaudeのAPIキーが正しくありません。設定を確かめてください。") from e
    except anthropic.PermissionDeniedError as e:
        raise UserError("このAPIキーではAIを使えません。Claude Consoleの権限を確かめてください。") from e
    except anthropic.RateLimitError as e:
        raise UserError("ClaudeのAPIが混み合っているか、利用上限に達しました。時間をおいてやり直してください。") from e
    except anthropic.APIStatusError as e:
        if "credit balance" in str(e):
            raise UserError("ClaudeのAPIの残高が足りません。Claude Consoleで追加してください。") from e
        raise UserError(f"ClaudeのAPIがエラーを返しました（{e.status_code}）。時間をおいてやり直してください。") from e
    except anthropic.APIConnectionError as e:
        raise UserError("ClaudeのAPIにつながりません。インターネット接続を確かめてください。") from e
    except (TypeError, anthropic.AnthropicError) as e:  # 鍵がどこにもないとき
        raise UserError("ClaudeのAPIキーを設定してください。") from e
    raise UserError("AIの答えを読み取れませんでした。「やり直す」を押してください。")

"""模型价格表。

优先用 OpenRouter 的公开价格（美元 / token，按实时汇率折成元 / 百万 token），
拉不到就用内置表，插件配置里的覆盖项优先级最高。
"""

from __future__ import annotations

import json
import os
import time
import urllib.request

OPENROUTER_URL = "https://openrouter.ai/api/v1/models"
FX_URLS = (
    "https://open.er-api.com/v6/latest/USD",
    "https://api.exchangerate-api.com/v4/latest/USD",
)

CACHE_TTL = 86400
RETRY_GAP = 1800
FETCH_TIMEOUT = 20
FALLBACK_FX = 7.2

# 元 / 百万 token，(未命中输入价, 命中输入价)
BUILTIN = (
    ("deepseek-v4-pro", 3.0, 0.025),
    ("deepseek-v4-flash", 1.0, 0.02),
    ("deepseek-v3", 2.0, 0.5),
    ("minimax-m3.1-flash", 1.0, 0.2),
    ("minimax-m3", 2.1, 0.42),
    ("ernie-5.5-flash", 2.0, 0.1),
    ("sensenova-6.8-flash", 3.0, 0.6),
    ("glm-5.3", 1.0, 0.2),
    ("kimi-k3", 1.0, 0.2),
    ("gpt-oss-120b", 0.6, 0.06),
)

_SUFFIXES = ("-latest", "-preview")


def _norm(name: str) -> str:
    """去掉厂商前缀和渠道后缀。"""
    text = (name or "").strip().lower()
    text = text.lstrip("~")
    if "/" in text:
        text = text.split("/", 1)[1]
    for sep in (":", "@"):
        if sep in text:
            text = text.split(sep, 1)[0]
    return text


def _strip_version(name: str) -> str:
    out = name
    for suffix in _SUFFIXES:
        if out.endswith(suffix):
            out = out[: -len(suffix)]
            break
    if len(out) > 5 and out[-5] == "-" and out[-4:].isdigit():
        out = out[:-5]
    return out


def _parse_override(value):
    text = str(value or "").replace("，", ",").strip()
    if not text:
        return None
    parts = text.split(",")
    if len(parts) < 2:
        return None
    try:
        return float(parts[0]), float(parts[1])
    except (TypeError, ValueError):
        return None


def _fetch_fx() -> float:
    for url in FX_URLS:
        try:
            with urllib.request.urlopen(url, timeout=FETCH_TIMEOUT) as resp:
                data = json.loads(resp.read().decode())
            rate = (data.get("rates") or {}).get("CNY")
            if rate:
                return float(rate)
        except Exception:
            continue
    return 0.0


def _fetch_openrouter(fx: float):
    with urllib.request.urlopen(OPENROUTER_URL, timeout=FETCH_TIMEOUT) as resp:
        data = json.loads(resp.read().decode())
    out = {}
    for item in data.get("data") or []:
        raw = str(item.get("id") or "")
        if not raw:
            continue
        pricing = item.get("pricing") or {}
        try:
            per_token = float(pricing.get("prompt"))
        except (TypeError, ValueError):
            continue
        if per_token <= 0:
            continue
        miss = per_token * 1e6 * fx
        try:
            hit = float(pricing.get("input_cache_read")) * 1e6 * fx
        except (TypeError, ValueError):
            hit = 0.0
        # 没有缓存读价，或者比未命中还贵，就按不打折算
        if hit <= 0 or hit > miss:
            hit = miss
        out[raw] = {"miss": round(miss, 4), "hit": round(hit, 4)}
    return out


class PriceBook:
    """价格查询。远端表优先，内置表兜底。"""

    def __init__(self, path: str):
        self.path = path
        self.fx = 0.0
        self.source = "builtin"
        self.fetched_at = 0
        self._next_try = 0.0
        self._models = {}
        self._exact = {}
        self._loose = {}
        self._load()

    # ------------------------------------------------------------ 存取

    def _load(self) -> None:
        try:
            with open(self.path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
        except (OSError, ValueError):
            return
        models = data.get("models")
        if not isinstance(models, dict) or not models:
            return
        self._models = models
        try:
            self.fx = float(data.get("fx") or 0)
        except (TypeError, ValueError):
            self.fx = 0.0
        self.source = str(data.get("source") or "cache")
        try:
            self.fetched_at = int(data.get("fetched_at") or 0)
        except (TypeError, ValueError):
            self.fetched_at = 0
        self._rebuild()

    def _save(self) -> None:
        folder = os.path.dirname(self.path)
        try:
            if folder:
                os.makedirs(folder, exist_ok=True)
            tmp = self.path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump(
                    {
                        "fetched_at": self.fetched_at,
                        "fx": self.fx,
                        "source": self.source,
                        "models": self._models,
                    },
                    fh,
                    ensure_ascii=False,
                )
            os.replace(tmp, self.path)
        except OSError:
            pass

    def _rebuild(self) -> None:
        self._exact = {}
        self._loose = {}
        for raw, item in self._models.items():
            if not isinstance(item, dict):
                continue
            try:
                miss = float(item.get("miss"))
                hit = float(item.get("hit"))
            except (TypeError, ValueError):
                continue
            key = _norm(raw)
            if not key or miss <= 0:
                continue
            self._exact.setdefault(key, (miss, hit, raw))
            loose = _strip_version(key)
            if loose != key:
                self._loose.setdefault(loose, (miss, hit, raw))

    # ------------------------------------------------------------ 刷新

    def refresh(self, force: bool = False) -> bool:
        now = time.time()
        if not force:
            if self._models and now - self.fetched_at < CACHE_TTL:
                return False
            if now < self._next_try:
                return False
        try:
            fx = _fetch_fx() or FALLBACK_FX
            models = _fetch_openrouter(fx)
        except Exception:
            self._next_try = now + RETRY_GAP
            return False
        if not models:
            self._next_try = now + RETRY_GAP
            return False
        self.fx = fx
        self._models = models
        self.source = "openrouter"
        self.fetched_at = int(now)
        self._next_try = 0.0
        self._rebuild()
        self._save()
        return True

    # ------------------------------------------------------------ 查询

    def lookup(self, model: str, overrides=None):
        """返回 (未命中价, 命中价, 依据, 来源)。"""
        name = (model or "").strip()
        if not name:
            return 0.0, 0.0, "", "none"
        low = name.lower()

        if isinstance(overrides, dict):
            for key, val in overrides.items():
                if not key or key.lower() not in low:
                    continue
                pair = _parse_override(val)
                if pair:
                    return pair[0], pair[1], key, "manual"

        key = _norm(name)

        # 内置表是核对过的官方价，比聚合渠道价贴近实际
        for builtin_key, miss, hit in sorted(BUILTIN, key=lambda r: len(r[0]), reverse=True):
            if builtin_key in key:
                return miss, hit, builtin_key, "builtin"

        if key in self._exact:
            miss, hit, raw = self._exact[key]
            return miss, hit, raw, self.source

        loose = _strip_version(key)
        if loose in self._loose:
            miss, hit, raw = self._loose[loose]
            return miss, hit, raw, self.source
        if loose in self._exact:
            miss, hit, raw = self._exact[loose]
            return miss, hit, raw, self.source

        best = None
        for cand, val in self._exact.items():
            if cand.startswith(loose) or loose.startswith(cand):
                gap = abs(len(cand) - len(loose))
                if gap <= 4 and (best is None or gap < best[0]):
                    best = (gap, val)
        if best:
            miss, hit, raw = best[1]
            return miss, hit, raw, self.source

        return 0.0, 0.0, "", "none"

    def status(self) -> dict:
        now = int(time.time())
        return {
            "source": self.source,
            "fx": round(self.fx, 4),
            "count": len(self._models),
            "fetched_at": self.fetched_at,
            "age": now - self.fetched_at if self.fetched_at else 0,
        }

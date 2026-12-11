"""前缀守卫。

上下文窗口攒够轮数才裁一次，窗口内的开头保持不变。
工具列表按名字排序，消掉顺序抖动。
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import sqlite3
import time
from collections import Counter
from datetime import datetime, timezone

from astrbot.api import AstrBotConfig, logger
from astrbot.api.event import AstrMessageEvent, filter
from astrbot.api.star import Context, Star

try:
    from .pricing import PriceBook
except ImportError:
    import importlib.util

    _spec = importlib.util.spec_from_file_location(
        "astrbot_plugin_cache_hit_boost_pricing",
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "pricing.py"),
    )
    _pricing_mod = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_pricing_mod)
    PriceBook = _pricing_mod.PriceBook

PLUGIN_NAME = "astrbot_plugin_cache_hit_boost"
DATA_DIR = os.path.join("data", "plugin_data", PLUGIN_NAME)
STATS_FILE = os.path.join(DATA_DIR, "stats.json")
PRICE_FILE = os.path.join(DATA_DIR, "prices.json")

SERIES_MAX = 240
TRIMS_MAX = 60
SESSIONS_MAX = 300
FLUSH_INTERVAL = 10.0
PRICE_REFRESH = 21600.0
PAYLOAD_TTL = 8.0


def _digest(value) -> str:
    text = "" if value is None else str(value)
    return hashlib.sha1(text.encode("utf-8", "ignore")).hexdigest()[:12]


def _role(msg) -> str:
    if isinstance(msg, dict):
        return str(msg.get("role") or "")
    return str(getattr(msg, "role", "") or "")


def _is_turn_start(msg) -> bool:
    if _role(msg) != "user":
        return False
    if isinstance(msg, dict) and (msg.get("tool_call_id") or msg.get("_no_save")):
        return False
    return True


def _split_head(msgs):
    """开头的非 user 消息单独留出来，裁剪时不动它们。"""
    i = 0
    while i < len(msgs) and not _is_turn_start(msgs[i]):
        i += 1
    return list(msgs[:i]), list(msgs[i:])


def _split_rounds(msgs):
    rounds = []
    cur = []
    for msg in msgs:
        if _is_turn_start(msg) and cur:
            rounds.append(cur)
            cur = [msg]
        else:
            cur.append(msg)
    if cur:
        rounds.append(cur)
    return rounds


def _tool_list(req):
    tool_set = getattr(req, "func_tool", None)
    if tool_set is None:
        return None
    raw = getattr(tool_set, "tools", None)
    return raw if isinstance(raw, list) else None


def _tool_names(req) -> str:
    raw = _tool_list(req)
    if not raw:
        return ""
    return ",".join(str(getattr(t, "name", "") or "") for t in raw)


def _sort_tools(req) -> bool:
    raw = _tool_list(req)
    if not raw or len(raw) < 2:
        return False
    names = [str(getattr(t, "name", "") or "") for t in raw]
    if names == sorted(names):
        return False
    raw.sort(key=lambda t: str(getattr(t, "name", "") or ""))
    return True


def _usage_tokens(usage):
    if usage is None:
        return 0, 0, 0

    def get(key):
        if isinstance(usage, dict):
            return usage.get(key, 0) or 0
        return getattr(usage, key, 0) or 0

    cached = int(get("input_cached"))
    other = int(get("input_other"))
    output = int(get("output"))

    if not (cached or other):
        # 只给总量的厂商，按缓存字段反推
        cached = int(get("cache_read_input_tokens") or get("cached_tokens"))
        total_in = int(get("prompt_tokens"))
        if total_in >= cached:
            other = total_in - cached

    if not output:
        output = int(get("completion_tokens"))

    return cached, other, output


class PrefixGuard(Star):
    def __init__(self, context: Context, config: AstrBotConfig):
        super().__init__(context)
        self.cfg = config
        self._last_flush = 0.0
        self._dirty = False
        self._umo_cache = {}
        self._stats = self._load_stats()
        self._prices = PriceBook(PRICE_FILE)
        self._price_task = None
        self._payload_cache = (0.0, None)

    # ---------------------------------------------------------------- 配置

    def _conf(self, key, default):
        try:
            value = self.cfg.get(key, default)
        except Exception:
            return default
        return default if value is None else value

    @property
    def enabled(self) -> bool:
        return bool(self._conf("enabled", True))

    @property
    def keep_turns(self) -> int:
        return max(2, int(self._conf("keep_turns", 12)))

    @property
    def trigger_turns(self) -> int:
        raw = int(self._conf("trigger_turns", 20))
        return max(self.keep_turns + 1, raw)

    # ---------------------------------------------------------------- 存储

    def _empty_stats(self):
        return {
            "since": time.time(),
            "totals": {
                "req": 0,
                "cached": 0,
                "other": 0,
                "output": 0,
                "trim_events": 0,
                "trimmed": 0,
                "sorted": 0,
                "sp_changed": 0,
                "tool_changed": 0,
                "last_rate": 0.0,
            },
            "series": [],
            "sessions": {},
            "trims": [],
        }

    def _load_stats(self):
        base = self._empty_stats()
        try:
            with open(STATS_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                for key, default in base.items():
                    if key not in data:
                        data[key] = default
                    elif isinstance(default, dict) and isinstance(data[key], dict):
                        for sub, sub_default in default.items():
                            data[key].setdefault(sub, sub_default)
                return data
        except FileNotFoundError:
            pass
        except Exception as exc:
            logger.warning(f"[cache_hit_boost] 统计读取失败: {exc}")
        return base

    def _flush(self, force: bool = False) -> None:
        now = time.time()
        if not force and (not self._dirty or now - self._last_flush < FLUSH_INTERVAL):
            return
        try:
            os.makedirs(DATA_DIR, exist_ok=True)
            tmp = STATS_FILE + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(self._stats, f, ensure_ascii=False)
            os.replace(tmp, STATS_FILE)
            self._last_flush = now
            self._dirty = False
        except Exception as exc:
            logger.warning(f"[cache_hit_boost] 统计写入失败: {exc}")

    def _session(self, umo: str):
        sessions = self._stats["sessions"]
        item = sessions.get(umo)
        if item is None:
            if len(sessions) >= SESSIONS_MAX:
                oldest = min(sessions.items(), key=lambda kv: kv[1].get("last", 0))
                sessions.pop(oldest[0], None)
            item = {
                "req": 0,
                "cached": 0,
                "other": 0,
                "output": 0,
                "rounds": 0,
                "trimmed": 0,
                "last": 0.0,
                "last_rate": 0.0,
                "sp_h": "",
                "tool_h": "",
            }
            sessions[umo] = item
        return item

    def _reset(self) -> None:
        since = self._stats.get("since")
        self._stats = self._empty_stats()
        if since:
            self._stats["since"] = since
        self._dirty = True
        self._flush(force=True)

    # ---------------------------------------------------------------- 钩子

    @filter.on_llm_request(priority=-99999)
    async def guard(self, event: AstrMessageEvent, req) -> None:
        if not self.enabled or req is None:
            return
        try:
            umo = str(getattr(event, "unified_msg_origin", "") or "")
            totals = self._stats["totals"]

            if bool(self._conf("sort_tools", True)) and _sort_tools(req):
                totals["sorted"] += 1

            ctx = list(req.contexts or [])
            if not ctx:
                return

            head, rest = _split_head(ctx)
            rounds = _split_rounds(rest)
            before = len(rounds)

            session = self._session(umo)

            sp_hash = _digest(req.system_prompt or "")
            tool_hash = _digest(_tool_names(req))
            if session["sp_h"] and session["sp_h"] != sp_hash:
                totals["sp_changed"] += 1
            if session["tool_h"] and session["tool_h"] != tool_hash:
                totals["tool_changed"] += 1
            session["sp_h"] = sp_hash
            session["tool_h"] = tool_hash
            session["rounds"] = before
            session["last"] = time.time()

            if before > self.trigger_turns:
                kept = rounds[-self.keep_turns :]
                req.contexts = head + [msg for rnd in kept for msg in rnd]
                dropped = before - len(kept)
                totals["trim_events"] += 1
                totals["trimmed"] += dropped
                session["trimmed"] += dropped
                self._stats["trims"].append(
                    {
                        "t": int(time.time()),
                        "umo": umo,
                        "before": before,
                        "after": len(kept),
                    }
                )
                del self._stats["trims"][:-TRIMS_MAX]

            self._dirty = True
            self._flush()
        except Exception as exc:
            logger.warning(f"[cache_hit_boost] 上下文处理失败: {exc}")

    @filter.on_llm_response(priority=-99999)
    async def record(self, event, resp) -> None:
        try:
            usage = getattr(resp, "usage", None)
            if usage is None:
                usage = getattr(getattr(resp, "raw_completion", None), "usage", None)
            cached, other, output = _usage_tokens(usage)
            umo = str(getattr(event, "unified_msg_origin", "") or "")
            total_in = cached + other
            rate = round(cached / total_in * 100, 1) if total_in else 0.0

            totals = self._stats["totals"]
            totals["req"] += 1
            totals["cached"] += cached
            totals["other"] += other
            totals["output"] += output
            totals["last_rate"] = rate

            session = self._session(umo)
            session["req"] += 1
            session["cached"] += cached
            session["other"] += other
            session["output"] += output
            session["last"] = time.time()
            session["last_rate"] = rate

            self._stats["series"].append([int(time.time()), cached, other])
            del self._stats["series"][:-SERIES_MAX]
            self._dirty = True
            self._flush()
        except Exception as exc:
            logger.warning(f"[cache_hit_boost] 用量记录失败: {exc}")

    # ---------------------------------------------------------------- 指令

    @filter.permission_type(filter.PermissionType.ADMIN)
    @filter.command("prefix")
    async def cmd_prefix(self, event: AstrMessageEvent, action: str = ""):
        """查看缓存命中统计。"""
        key = action.strip().lower()

        if key in ("reset", "clear"):
            self._reset()
            yield event.plain_result("统计已清空。")
            return

        if key == "here":
            umo = str(getattr(event, "unified_msg_origin", "") or "")
            item = self._stats["sessions"].get(umo)
            if not item:
                yield event.plain_result("当前会话还没有记录。")
                return
            total_in = item["cached"] + item["other"]
            rate = item["cached"] / total_in * 100 if total_in else 0.0
            yield event.plain_result(
                f"当前会话 {item['rounds']} 轮\n"
                f"请求 {item['req']} 次\n"
                f"缓存命中 {item['cached']:,} / 输入 {total_in:,}，命中率 {rate:.1f}%\n"
                f"裁剪移除 {item['trimmed']} 轮"
            )
            return

        totals = self._stats["totals"]
        total_in = totals["cached"] + totals["other"]
        rate = totals["cached"] / total_in * 100 if total_in else 0.0
        saved = int(totals["cached"] * 0.9)

        umo = str(getattr(event, "unified_msg_origin", "") or "")
        picked = self._detect_model(umo)
        models = self._db_models("", days=1)
        money = sum(row["saved"] for row in models)

        yield event.plain_result(
            f"请求 {totals['req']} 次\n"
            f"缓存命中 {totals['cached']:,} / 输入 {total_in:,}，命中率 {rate:.1f}%\n"
            f"等效节约 ¥{money:.4f}（{picked['model'] or '未知模型'}）\n"
            f"裁剪 {totals['trim_events']} 次，移除 {totals['trimmed']} 轮\n"
            f"工具重排 {totals['sorted']} 次\n"
            f"system_prompt 变化 {totals['sp_changed']} 次，工具列表变化 {totals['tool_changed']} 次"
        )

    # ---------------------------------------------------------------- 看板

    async def initialize(self) -> None:
        ok = 0
        for route in (f"/{PLUGIN_NAME}/stats", "/prefix_guard/stats"):
            try:
                self.context.register_web_api(
                    route, self._api_stats, ["GET"], "前缀缓存统计"
                )
                ok += 1
            except Exception as exc:
                logger.warning(f"[cache_hit_boost] 注册接口失败: {exc}")

        try:
            await asyncio.to_thread(self._prices.refresh)
        except Exception as exc:
            logger.warning(f"[cache_hit_boost] 价格表拉取失败: {exc}")
        self._price_task = asyncio.create_task(self._price_loop())

        status = self._prices.status()
        logger.info(
            f"[cache_hit_boost] 看板接口 {ok} 条已注册，保留 {self.keep_turns} 轮 / 触发 {self.trigger_turns} 轮；"
            f"价格来源 {status['source']}，{status['count']} 个模型"
        )

    async def _price_loop(self) -> None:
        while True:
            try:
                await asyncio.sleep(PRICE_REFRESH)
                await asyncio.to_thread(self._prices.refresh)
            except asyncio.CancelledError:
                return
            except Exception as exc:
                logger.warning(f"[cache_hit_boost] 价格表刷新失败: {exc}")

    async def terminate(self) -> None:
        if self._price_task is not None:
            self._price_task.cancel()
            self._price_task = None
        self._flush(force=True)

    def _diagnose(self, models=None) -> dict:
        max_turns = None
        try:
            config = self.context.get_config()
            compression = config.get("agent", {}).get("config", {}).get("compression", {})
            max_turns = compression.get("max_turns")
        except Exception:
            pass

        limited = False
        if isinstance(max_turns, int) and max_turns > 0:
            limited = max_turns <= self.trigger_turns

        # 请求量够多却几乎不命中的模型，前缀再稳也拿不到缓存
        dead = [
            row for row in (models or []) if row["req"] >= 5 and row["rate"] <= 3.0
        ]
        # 实测能命中的模型，拿来当参照
        good = [
            row for row in (models or []) if row["req"] >= 5 and row["rate"] >= 20.0
        ]

        switch = None
        if dead and good:
            best = max(good, key=lambda r: r["rate"])
            best_miss, best_hit, best_key, _ = self._prices.lookup(
                best["model"], self._price_overrides()
            )
            if best_key and best_miss > best_hit:
                rate = best["rate"] / 100.0
                gain = 0.0
                tokens = 0
                for row in dead:
                    total_in = row["cached"] + row["other"]
                    tokens += total_in
                    gain += total_in * rate * (best_miss - best_hit) / 1_000_000
                if gain > 0:
                    switch = {
                        "to": best["model"],
                        "rate": best["rate"],
                        "tokens": tokens,
                        "gain": round(gain, 2),
                    }

        return {
            "max_turns": max_turns,
            "limited": limited,
            "suggest": self.trigger_turns + 1,
            "dead_models": [row["model"] for row in dead],
            "switch": switch,
        }

    def _db_path(self):
        here = os.path.abspath(__file__)
        root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(here))))
        for candidate in (
            os.path.join(root, "data", "data_v4.db"),
            os.path.join("data", "data_v4.db"),
        ):
            if os.path.isfile(candidate):
                return candidate
        return None

    @staticmethod
    def _to_ts(value) -> int:
        try:
            moment = datetime.fromisoformat(str(value))
        except (TypeError, ValueError):
            return 0
        if moment.tzinfo is None:
            moment = moment.replace(tzinfo=timezone.utc)
        return int(moment.timestamp())

    # ------------------------------------------------------------ 模型侦测

    def _config_model(self, umo: str) -> str:
        """会话配置里名义上的主对话模型。"""
        try:
            conf = self.context.get_config(umo or None)
            return str(
                conf.get("agent", {})
                .get("config", {})
                .get("model", {})
                .get("provider_id")
                or ""
            )
        except Exception:
            return ""

    def _db_models(self, umo: str = "", days: int = 7, sessions_only: bool = False):
        """按模型统计请求量。umo 为空时统计全部会话。"""
        path = self._db_path()
        if not path:
            return []
        sql = (
            "SELECT provider_model, COUNT(*), "
            "COALESCE(SUM(token_input_cached),0), COALESCE(SUM(token_input_other),0) "
            "FROM chat_request_stats "
            "WHERE created_at >= datetime('now', ?) "
            "AND provider_model IS NOT NULL AND provider_model != ''"
        )
        params = [f"-{int(days)} days"]
        if umo:
            sql += " AND umo = ?"
            params.append(umo)
        elif sessions_only:
            # 插件内部的图片描述、标题生成不算对话
            sql += " AND umo IS NOT NULL AND umo != ''"
        sql += " GROUP BY provider_model ORDER BY 2 DESC LIMIT 12"
        try:
            conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=3)
        except Exception:
            return []
        try:
            rows = conn.cursor().execute(sql, params).fetchall()
        except Exception:
            return []
        finally:
            conn.close()

        out = []
        for model, count, cached, other in rows:
            total = (cached or 0) + (other or 0)
            miss, hit, key, source = self._prices.lookup(model, self._price_overrides())
            out.append(
                {
                    "model": model,
                    "req": count,
                    "cached": cached or 0,
                    "other": other or 0,
                    "rate": round((cached or 0) / total * 100, 1) if total else 0.0,
                    "saved": round((cached or 0) * (miss - hit) / 1_000_000, 4),
                    "priced": bool(key),
                    "price_source": source,
                    "miss_price": round(miss, 4),
                    "hit_price": round(hit, 4),
                }
            )
        return out

    def _db_recent_model(self, umo: str = "", limit: int = 30) -> str:
        """最近若干条请求里出现最多的模型，反映当前在用的那个。"""
        path = self._db_path()
        if not path:
            return ""
        sql = (
            "SELECT provider_model FROM chat_request_stats "
            "WHERE provider_model IS NOT NULL AND provider_model != ''"
        )
        params = []
        if umo:
            sql += " AND umo = ?"
            params.append(umo)
        sql += " ORDER BY created_at DESC LIMIT ?"
        params.append(int(limit))
        try:
            conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=3)
        except Exception:
            return ""
        try:
            rows = conn.cursor().execute(sql, params).fetchall()
        except Exception:
            return ""
        finally:
            conn.close()
        counter = Counter(row[0] for row in rows)
        return counter.most_common(1)[0][0] if counter else ""

    def _detect_model(self, umo: str, req=None, event=None) -> dict:
        """按请求记录判实际在用的模型，不依赖配置文件放在哪。

        优先级：本次请求显式指定 > 会话内选择的模型 > 请求表里的实际记录 > 会话配置。
        """
        if req is not None:
            picked = getattr(req, "model", None)
            if picked:
                return {"model": str(picked), "source": "request"}
        if event is not None:
            try:
                picked = event.get_extra("selected_model")
            except Exception:
                picked = None
            if picked:
                return {"model": str(picked), "source": "session"}

        conf_model = self._config_model(umo)
        rows = self._db_models(umo, days=7)
        if rows:
            return {"model": rows[0]["model"], "source": "actual", "config": conf_model}
        if conf_model:
            return {"model": conf_model, "source": "config"}
        return {"model": "", "source": "none"}

    def _price_overrides(self):
        """支持每行 模型片段=未命中价,命中价，也认 JSON 对象。"""
        raw = self._conf("price_overrides", "")
        if isinstance(raw, dict):
            return raw
        text = str(raw or "").strip()
        if not text:
            return {}
        if text.startswith("{"):
            try:
                data = json.loads(text)
                return data if isinstance(data, dict) else {}
            except Exception:
                return {}
        out = {}
        for line in text.splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, val = line.partition("=")
            key, val = key.strip(), val.strip()
            if key and val:
                out[key] = val
        return out

    # ------------------------------------------------------------ 配置档案

    @staticmethod
    def _role_model(conf, role: str) -> str:
        try:
            if role == "main":
                return str(
                    conf.get("agent", {})
                    .get("config", {})
                    .get("model", {})
                    .get("provider_id")
                    or ""
                )
            if role == "vision":
                return str(
                    conf.get("provider_settings", {}).get(
                        "default_image_caption_provider_id"
                    )
                    or ""
                )
            if role == "compress":
                return str(
                    conf.get("agent", {})
                    .get("config", {})
                    .get("compression", {})
                    .get("provider_id")
                    or ""
                )
        except Exception:
            pass
        return ""

    def _profiles(self):
        """所有配置文件，带主对话、视觉、压缩三个模型。"""
        out = []
        try:
            mgr = self.context.astrbot_config_mgr
            infos = mgr.get_conf_list()
        except Exception:
            return out
        for info in infos or []:
            cid = str(info.get("id") or "")
            try:
                conf = mgr.confs.get(cid)
            except Exception:
                conf = None
            if conf is None:
                continue
            raw_name = str(info.get("name") or "").strip()
            if not raw_name or raw_name == cid:
                raw_name = "默认配置" if cid == "default" else cid[:8]
            out.append(
                {
                    "id": cid,
                    "name": raw_name,
                    "path": str(info.get("path") or ""),
                    "main_model": self._role_model(conf, "main"),
                    "vision_model": self._role_model(conf, "vision"),
                    "compress_model": self._role_model(conf, "compress"),
                }
            )
        return out

    def _conf_id_for(self, umo: str) -> str:
        if not umo:
            return "default"
        if umo in self._umo_cache:
            return self._umo_cache[umo]
        cid = "default"
        try:
            info = self.context.astrbot_config_mgr.get_conf_info(umo)
            cid = str(info.get("id") or "default")
        except Exception:
            pass
        self._umo_cache[umo] = cid
        return cid

    @staticmethod
    def _role_of(model: str, profile: dict) -> str:
        """按配置里担任的角色给模型打标。"""
        name = (model or "").lower()
        if not name:
            return "other"
        for role, key in (
            ("main", "main_model"),
            ("vision", "vision_model"),
            ("compress", "compress_model"),
        ):
            target = str(profile.get(key) or "").split("/")[-1].lower()
            if target and target in name:
                return role
        return "other"

    def _db_by_conf(self, hours: int = 24, profiles=None):
        """按配置文件聚合消耗，模型带上角色标签。"""
        path = self._db_path()
        if not path:
            return []
        try:
            conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=3)
        except Exception:
            return []
        try:
            rows = conn.cursor().execute(
                "SELECT umo, provider_model, COUNT(*), "
                "COALESCE(SUM(token_input_cached),0), COALESCE(SUM(token_input_other),0) "
                "FROM chat_request_stats WHERE created_at >= datetime('now', ?) "
                "AND provider_model IS NOT NULL AND provider_model != '' "
                "GROUP BY umo, provider_model",
                (f"-{int(hours)} hours",),
            ).fetchall()
        except Exception:
            return []
        finally:
            conn.close()

        if profiles is None:
            profiles = self._profiles()
        by_id = {p["id"]: p for p in profiles}
        overrides = self._price_overrides()
        buckets = {}

        for umo, model, count, cached, other in rows:
            cid = self._conf_id_for(umo or "")
            item = buckets.get(cid)
            if item is None:
                meta = by_id.get(cid) or {}
                item = {
                    "id": cid,
                    "name": meta.get("name", cid[:8]),
                    "main_model": meta.get("main_model", ""),
                    "vision_model": meta.get("vision_model", ""),
                    "compress_model": meta.get("compress_model", ""),
                    "req": 0,
                    "cached": 0,
                    "other": 0,
                    "saved": 0.0,
                    "models": {},
                    "umos": set(),
                }
                buckets[cid] = item

            miss, hit, key, source = self._prices.lookup(model, overrides)
            money = cached * (miss - hit) / 1_000_000 if key else 0.0
            item["req"] += count
            item["cached"] += cached
            item["other"] += other
            item["saved"] += money

            role = self._role_of(model, by_id.get(cid) or {})
            slot = item["models"].setdefault(
                model,
                {
                    "model": model,
                    "role": role,
                    "req": 0,
                    "cached": 0,
                    "other": 0,
                    "saved": 0.0,
                    "priced": bool(key),
                    "price_source": source,
                    "miss_price": round(miss, 4),
                    "hit_price": round(hit, 4),
                },
            )
            item["umos"].add(umo or "")
            slot["req"] += count
            slot["cached"] += cached
            slot["other"] += other
            slot["saved"] += money

        out = []
        for item in buckets.values():
            total = item["cached"] + item["other"]
            item["rate"] = round(item["cached"] / total * 100, 1) if total else 0.0
            item["saved"] = round(item["saved"], 4)
            umos = item.pop("umos", set())
            item["sessions"] = len([u for u in umos if u])
            item["plugin_only"] = not any(umos)
            models = sorted(item["models"].values(), key=lambda r: r["req"], reverse=True)
            for row in models:
                row_total = row["cached"] + row["other"]
                row["rate"] = (
                    round(row["cached"] / row_total * 100, 1) if row_total else 0.0
                )
                row["saved"] = round(row["saved"], 4)
            item["models"] = models

            # 配置声明的三个角色，各自实际跑了多少次
            roles = {}
            for role, key in (
                ("main", "main_model"),
                ("vision", "vision_model"),
                ("compress", "compress_model"),
            ):
                declared = str(item.get(key) or "")
                target = declared.split("/")[-1].lower()
                hit = None
                if target:
                    for row in models:
                        if target in str(row["model"]).lower():
                            hit = row
                            break
                roles[role] = {
                    "model": declared,
                    "req": hit["req"] if hit else 0,
                    "rate": hit["rate"] if hit else 0.0,
                    "saved": hit["saved"] if hit else 0.0,
                }
            item["roles"] = roles
            out.append(item)

        out.sort(key=lambda r: r["req"], reverse=True)
        return out

    def _db_series_by_conf(self, hours: int = 24):
        """每个配置各自的命中走势，按小时聚合。"""
        path = self._db_path()
        if not path:
            return {}
        try:
            conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=3)
        except Exception:
            return {}
        try:
            rows = conn.cursor().execute(
                "SELECT umo, created_at, COALESCE(token_input_cached,0), "
                "COALESCE(token_input_other,0) FROM chat_request_stats "
                "WHERE created_at >= datetime('now', ?) "
                "AND COALESCE(token_input_cached,0) + COALESCE(token_input_other,0) > 0",
                (f"-{int(hours)} hours",),
            ).fetchall()
        except Exception:
            return {}
        finally:
            conn.close()

        buckets = {}
        for umo, created_at, cached, other in rows:
            cid = self._conf_id_for(umo or "")
            hour = str(created_at)[:13]
            slot = buckets.setdefault(cid, {}).setdefault(hour, [0, 0])
            slot[0] += cached
            slot[1] += other

        out = {}
        for cid, hour_map in buckets.items():
            out[cid] = [
                [self._to_ts(f"{hour}:00:00"), val[0], val[1]]
                for hour, val in sorted(hour_map.items())
            ]
        return out

    def _db_snapshot(self, hours: int = 24):
        """读 AstrBot 自己的请求统计表。"""
        path = self._db_path()
        if not path:
            return None
        cutoff = f"-{int(hours)} hours"
        try:
            conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=3)
        except Exception:
            return None
        try:
            cur = conn.cursor()
            cur.execute(
                "SELECT COUNT(*), COALESCE(SUM(token_input_cached),0), "
                "COALESCE(SUM(token_input_other),0), COALESCE(SUM(token_output),0) "
                "FROM chat_request_stats WHERE created_at >= datetime('now', ?)",
                (cutoff,),
            )
            req, cached, other, output = cur.fetchone()

            # 真实对话和插件内部调用分开算，混在一起看不出问题
            cur.execute(
                "SELECT "
                "COALESCE(SUM(CASE WHEN umo IS NULL OR umo = '' THEN 1 ELSE 0 END),0), "
                "COALESCE(SUM(CASE WHEN umo IS NULL OR umo = '' THEN token_input_cached ELSE 0 END),0), "
                "COALESCE(SUM(CASE WHEN umo IS NULL OR umo = '' THEN token_input_other ELSE 0 END),0), "
                "COALESCE(SUM(CASE WHEN umo IS NOT NULL AND umo != '' THEN 1 ELSE 0 END),0), "
                "COALESCE(SUM(CASE WHEN umo IS NOT NULL AND umo != '' THEN token_input_cached ELSE 0 END),0), "
                "COALESCE(SUM(CASE WHEN umo IS NOT NULL AND umo != '' THEN token_input_other ELSE 0 END),0) "
                "FROM chat_request_stats WHERE created_at >= datetime('now', ?)",
                (cutoff,),
            )
            plug_req, plug_cached, plug_other, dlg_req, dlg_cached, dlg_other = (
                cur.fetchone()
            )

            # 单条会话只有系统提示词能命中，和多轮会话差很远
            cur.execute(
                "SELECT "
                "COALESCE(SUM(CASE WHEN n = 1 THEN c ELSE 0 END),0), "
                "COALESCE(SUM(CASE WHEN n = 1 THEN o ELSE 0 END),0), "
                "COALESCE(SUM(CASE WHEN n >= 2 THEN c ELSE 0 END),0), "
                "COALESCE(SUM(CASE WHEN n >= 2 THEN o ELSE 0 END),0) "
                "FROM (SELECT umo, COUNT(*) AS n, "
                "COALESCE(SUM(token_input_cached),0) AS c, "
                "COALESCE(SUM(token_input_other),0) AS o "
                "FROM chat_request_stats WHERE created_at >= datetime('now', ?) "
                "AND umo IS NOT NULL AND umo != '' GROUP BY umo)",
                (cutoff,),
            )
            solo_c, solo_o, multi_c, multi_o = cur.fetchone()

            cur.execute(
                "SELECT umo, COUNT(*), COALESCE(SUM(token_input_cached),0), "
                "COALESCE(SUM(token_input_other),0), COALESCE(SUM(token_output),0), "
                "MAX(created_at) "
                "FROM chat_request_stats WHERE created_at >= datetime('now', ?) "
                "AND umo IS NOT NULL AND umo != '' "
                "GROUP BY umo ORDER BY MAX(created_at) DESC LIMIT 50",
                (cutoff,),
            )
            session_rows = cur.fetchall()

            cur.execute(
                "SELECT strftime('%Y-%m-%d %H:00:00', created_at) AS h, "
                "COALESCE(SUM(token_input_cached),0), "
                "COALESCE(SUM(token_input_other),0) "
                "FROM chat_request_stats WHERE created_at >= datetime('now', ?) "
                "GROUP BY h ORDER BY h",
                (cutoff,),
            )
            series_rows = cur.fetchall()
        except Exception:
            return None
        finally:
            conn.close()

        local_sessions = self._stats["sessions"]
        sessions = []
        for umo, count, c, o, out, last_at in session_rows:
            total = c + o
            local = local_sessions.get(umo, {})
            sessions.append(
                {
                    "umo": umo,
                    "req": count,
                    "rounds": local.get("rounds", 0),
                    "cached": c,
                    "other": o,
                    "output": out,
                    "rate": round(c / total * 100, 1) if total else 0.0,
                    "last_rate": local.get("last_rate", 0.0),
                    "trimmed": local.get("trimmed", 0),
                    "last": self._to_ts(last_at),
                }
            )

        series = [
            [self._to_ts(row[0]), row[1], row[2]] for row in series_rows
        ]
        last_rate = 0.0
        if series:
            tail_cached, tail_other = series[-1][1], series[-1][2]
            if tail_cached + tail_other:
                last_rate = round(tail_cached / (tail_cached + tail_other) * 100, 1)

        plug_total = (plug_cached or 0) + (plug_other or 0)
        dlg_total = (dlg_cached or 0) + (dlg_other or 0)
        solo_total = (solo_c or 0) + (solo_o or 0)
        multi_total = (multi_c or 0) + (multi_o or 0)

        return {
            "hours": hours,
            "req": req,
            "cached": cached,
            "other": other,
            "output": output,
            "last_rate": last_rate,
            "sessions": sessions,
            "series": series,
            "plug_req": plug_req or 0,
            "plug_rate": round((plug_cached or 0) / plug_total * 100, 1) if plug_total else 0.0,
            "dlg_req": dlg_req or 0,
            "dlg_rate": round((dlg_cached or 0) / dlg_total * 100, 1) if dlg_total else 0.0,
            "solo_rate": round((solo_c or 0) / solo_total * 100, 1) if solo_total else 0.0,
            "solo_tokens": solo_total,
            "multi_rate": round((multi_c or 0) / multi_total * 100, 1) if multi_total else 0.0,
            "multi_tokens": multi_total,
        }

    def _payload(self) -> dict:
        now = time.time()
        cached_at, cached = self._payload_cache
        if cached is not None and now - cached_at < PAYLOAD_TTL:
            return cached

        totals = self._stats["totals"]
        snapshot = self._db_snapshot()
        models = self._db_models("", days=1)
        profiles = self._profiles()
        by_conf = self._db_by_conf(24, profiles)
        session_models = self._db_models("", days=1, sessions_only=True)
        conf_model = self._config_model("")

        # 主对话模型看最近请求，配置改过之后不会被旧数据带偏
        recent_model = self._db_recent_model("")
        if recent_model:
            main_model, main_source = recent_model, "actual"
        elif session_models:
            main_model, main_source = session_models[0]["model"], "actual"
        elif models:
            main_model, main_source = models[0]["model"], "actual"
        elif conf_model:
            main_model, main_source = conf_model, "config"
        else:
            main_model, main_source = "", "none"

        miss_price, hit_price, price_key, price_source = self._prices.lookup(
            main_model, self._price_overrides()
        )

        if snapshot and snapshot["req"]:
            total_in = snapshot["cached"] + snapshot["other"]
            summary = {
                "req": snapshot["req"],
                "cached": snapshot["cached"],
                "other": snapshot["other"],
                "output": snapshot["output"],
                "rate": round(snapshot["cached"] / total_in * 100, 1) if total_in else 0.0,
                "last_rate": snapshot["last_rate"],
                "saved": int(snapshot["cached"] * 0.9),
                "hours": snapshot["hours"],
                "plug_req": snapshot.get("plug_req", 0),
                "plug_rate": snapshot.get("plug_rate", 0.0),
                "dlg_req": snapshot.get("dlg_req", 0),
                "dlg_rate": snapshot.get("dlg_rate", 0.0),
                "solo_rate": snapshot.get("solo_rate", 0.0),
                "solo_tokens": snapshot.get("solo_tokens", 0),
                "multi_rate": snapshot.get("multi_rate", 0.0),
                "multi_tokens": snapshot.get("multi_tokens", 0),
            }
            sessions = snapshot["sessions"]
            series = snapshot["series"]
        else:
            total_in = totals["cached"] + totals["other"]
            summary = {
                "req": totals["req"],
                "cached": totals["cached"],
                "other": totals["other"],
                "output": totals["output"],
                "rate": round(totals["cached"] / total_in * 100, 1) if total_in else 0.0,
                "last_rate": totals.get("last_rate", 0.0),
                "saved": int(totals["cached"] * 0.9),
                "hours": 0,
            }
            sessions = []
            for umo, item in self._stats["sessions"].items():
                item_in = item["cached"] + item["other"]
                sessions.append(
                    {
                        "umo": umo,
                        "req": item["req"],
                        "rounds": item.get("rounds", 0),
                        "cached": item["cached"],
                        "other": item["other"],
                        "output": item["output"],
                        "rate": round(item["cached"] / item_in * 100, 1) if item_in else 0.0,
                        "last_rate": item.get("last_rate", 0.0),
                        "trimmed": item.get("trimmed", 0),
                        "last": item.get("last", 0),
                    }
                )
            sessions.sort(key=lambda row: row["last"], reverse=True)
            series = self._stats["series"][-SERIES_MAX:]

        # 金额按每个模型自己的输入价算，主模型单独给一份
        saved_money = round(sum(row["saved"] for row in models), 4)

        # 给全局模型表补角色：视觉、压缩优先，主对话次之
        role_map = {}
        for prof in profiles:
            for role, key in (
                ("vision", "vision_model"),
                ("compress", "compress_model"),
                ("main", "main_model"),
            ):
                target = str(prof.get(key) or "").split("/")[-1].lower()
                if target:
                    role_map.setdefault(target, role)
        for row in models:
            name = str(row["model"]).lower()
            row["role"] = "other"
            for target, role in role_map.items():
                if target in name:
                    row["role"] = role
                    break

        main_cached, main_rate = 0, 0.0
        for row in (session_models or models):
            if row["model"] == main_model:
                main_cached, main_rate = row["cached"], row["rate"]
                break
        summary["saved_money"] = saved_money
        summary["saved_money_main"] = round(
            main_cached * (miss_price - hit_price) / 1_000_000, 4
        )
        summary["miss_price"] = miss_price
        summary["hit_price"] = hit_price
        summary["priced"] = bool(price_key)
        summary["price_source"] = price_source
        summary["main_model"] = main_model
        summary["model_source"] = main_source
        summary["config_model"] = conf_model
        summary["main_rate"] = main_rate
        summary["main_cached"] = main_cached

        rounds = [row["rounds"] for row in sessions if row["rounds"]]
        cold = len(sessions)
        total_req = summary["req"] or 0
        summary.update(
            {
                "trim_events": totals["trim_events"],
                "trimmed": totals["trimmed"],
                "sorted": totals["sorted"],
                "sp_changed": totals.get("sp_changed", 0),
                "tool_changed": totals.get("tool_changed", 0),
                "avg_rounds": round(sum(rounds) / len(rounds), 1) if rounds else 0,
                "since": int(self._stats.get("since", 0)),
                # 每个会话的第一条请求没有前缀可复用，天生不可能命中
                "cold_req": cold,
                "cold_share": round(cold / total_req * 100, 1) if total_req else 0.0,
            }
        )

        result = {
            "summary": summary,
            "series": series,
            "series_by_conf": self._db_series_by_conf(24),
            "sessions": sessions[:50],
            "models": models,
            "profiles": profiles,
            "by_conf": by_conf,
            "trims": self._stats["trims"][-30:][::-1],
            "config": {
                "enabled": self.enabled,
                "keep_turns": self.keep_turns,
                "trigger_turns": self.trigger_turns,
            },
            "pricing": self._prices.status(),
            "diagnostic": self._diagnose(models),
        }
        self._payload_cache = (now, result)
        return result

    async def _api_stats(self):
        return self._payload()

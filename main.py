"""前缀守卫。

上下文窗口攒够轮数才裁一次，窗口内的开头保持不变。
工具列表按名字排序，消掉顺序抖动。
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import time
from datetime import datetime, timezone

from astrbot.api import AstrBotConfig, logger
from astrbot.api.event import AstrMessageEvent, filter
from astrbot.api.star import Context, Star

PLUGIN_NAME = "astrbot_plugin_cache_hit_boost"
DATA_DIR = os.path.join("data", "plugin_data", PLUGIN_NAME)
STATS_FILE = os.path.join(DATA_DIR, "stats.json")

SERIES_MAX = 240
TRIMS_MAX = 60
SESSIONS_MAX = 300
FLUSH_INTERVAL = 10.0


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
        self._stats = self._load_stats()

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
        yield event.plain_result(
            f"请求 {totals['req']} 次\n"
            f"缓存命中 {totals['cached']:,} / 输入 {total_in:,}，命中率 {rate:.1f}%\n"
            f"等效节省 {saved:,} token\n"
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
        logger.info(
            f"[cache_hit_boost] 看板接口 {ok} 条已注册，保留 {self.keep_turns} 轮 / 触发 {self.trigger_turns} 轮"
        )

    async def terminate(self) -> None:
        self._flush(force=True)

    def _diagnose(self) -> dict:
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

        return {
            "max_turns": max_turns,
            "limited": limited,
            "suggest": self.trigger_turns + 1,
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
                "SELECT created_at, COALESCE(token_input_cached,0), "
                "COALESCE(token_input_other,0) "
                "FROM chat_request_stats WHERE created_at >= datetime('now', ?) "
                "AND COALESCE(token_input_cached,0) + COALESCE(token_input_other,0) > 0 "
                "ORDER BY created_at DESC LIMIT ?",
                (cutoff, SERIES_MAX),
            )
            series_rows = cur.fetchall()[::-1]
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

        return {
            "hours": hours,
            "req": req,
            "cached": cached,
            "other": other,
            "output": output,
            "last_rate": last_rate,
            "sessions": sessions,
            "series": series,
        }

    def _payload(self) -> dict:
        totals = self._stats["totals"]
        snapshot = self._db_snapshot()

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

        rounds = [row["rounds"] for row in sessions if row["rounds"]]
        summary.update(
            {
                "trim_events": totals["trim_events"],
                "trimmed": totals["trimmed"],
                "sorted": totals["sorted"],
                "sp_changed": totals.get("sp_changed", 0),
                "tool_changed": totals.get("tool_changed", 0),
                "avg_rounds": round(sum(rounds) / len(rounds), 1) if rounds else 0,
                "since": int(self._stats.get("since", 0)),
            }
        )

        return {
            "summary": summary,
            "series": series,
            "sessions": sessions[:50],
            "trims": self._stats["trims"][-30:][::-1],
            "config": {
                "enabled": self.enabled,
                "keep_turns": self.keep_turns,
                "trigger_turns": self.trigger_turns,
            },
            "diagnostic": self._diagnose(),
        }

    async def _api_stats(self):
        return self._payload()

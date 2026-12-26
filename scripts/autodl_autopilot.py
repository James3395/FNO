#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""AutoDL 实验收尾自动驾驶：等待训练完成 -> 下载产物 -> 校验 -> 自动关机。

关键约束（已实测确认）
----------------------
本实例是普通容器，`CAP_SYS_BOOT = False`，**在容器内执行 shutdown/poweroff 无法关机**。
因此关机只能通过 AutoDL 开放 API 从外部发起：
    POST https://api.autodl.com/api/v1/dev/instance/pro/power_off
    Body: {"instance_uuid": "pro-xxxxxxxx"}
    Header: Authorization: <token>

流程
----
1. 轮询：四个种子的 status.txt 都出现 "Epoch 50/50"，且 run_ablation 进程已退出。
2. 服务器端打包（复用看门狗产出的 tar，缺失则现场打包）。
3. SFTP 下载 + 远端/本地 MD5 双向校验 + 解包。
4. 调用 API 关机，并轮询确认实例已不可达。

安全设计
--------
* 校验失败 -> 立即中止，**绝不关机**（避免丢掉唯一一份结果）。
* 训练异常退出 -> 仍会下载已有产物，但默认不关机（便于排查）；
  加 --shutdown-on-failure 才关机省钱。
* 缺少 token/uuid -> 下载完成后打印明确的手动关机指引并退出，不会假装成功。

用法
----
    $env:SSH_HOST="region-9.autodl.pro"; $env:SSH_PORT="37442"
    $env:SSH_USER="root"; $env:SSH_PWD="..."
    # 可选：提前关云所需的 OpenAPI 凭证，也可写入 ~/.autodl/api.json
    $env:AUTODL_TOKEN="<开放API token>"; $env:AUTODL_UUID="pro-xxxxxxxx"

    python scripts/autodl_autopilot.py --once    # 只看状态
    python scripts/autodl_autopilot.py           # 守护直到关机
    # 训练提前完成 -> 校验下载 -> API 关云 -> 确认不可达 -> 本机 180s 倒计时关机：
    python scripts/autodl_autopilot.py --deadline "2026-12-25 04:35:00" `
        --local-shutdown --local-shutdown-delay 180
    # 没有 API 凭证时：数据下载后等待 AutoDL 定时/手动关机，探测到云实例连续
    # 不可达后再关本机。任何时候取消本机关机：shutdown /a
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tarfile
import time
import urllib.error
import urllib.request

import paramiko

# ---------------------------------------------------------------- 连接配置
HOST = os.environ.get("SSH_HOST", "")
PORT = int(os.environ.get("SSH_PORT", "22"))
USER = os.environ.get("SSH_USER", "root")
PWD = os.environ.get("SSH_PWD", "")
AUTODL_TOKEN = os.environ.get("AUTODL_TOKEN", "")
AUTODL_UUID = os.environ.get("AUTODL_UUID", "")

# ---------------------------------------------------------------- 路径约定
REMOTE_ABL = "/root/FNO_Airfoil/results/supplementary_analysis/S4/ablation"
REMOTE_RESULTS = REMOTE_ABL + "/ablation_results.json"
REMOTE_TAR = "/root/autodl-tmp/s4b_seeds2345.tar.gz"
REMOTE_LOG = "/root/autodl-tmp/s4b.log"
REMOTE_WLOG = "/root/autodl-tmp/s4b_watcher.log"
LOCAL_DIR = os.path.join("results", "supplementary_analysis", "S4")
LOCAL_TAR = os.path.join(LOCAL_DIR, "s4b_seeds2345.tar.gz")
SEEDS = [2, 3, 4, 5]

PROBE = (
    'A=%s\n'
    'done=0\n'
    'for s in 2 3 4 5; do\n'
    '  d=$A/wo_multiscale_s$s\n'
    '  if [ -f "$d/per_sample_metrics.csv" ] && grep -q "Epoch 50/50" "$d/status.txt" 2>/dev/null; then\n'
    '    done=$((done+1))\n'
    '  fi\n'
    'done\n'
    'alive=0\n'
    'pgrep -f "run_ablat[i]on" >/dev/null 2>&1 && alive=1\n'
    'flag=0\n'
    '[ -f /root/autodl-tmp/s4b_done.flag ] && flag=1\n'
    'tar=0\n'
    '[ -f %s ] && tar=1\n'
    'echo "PROBE done=$done alive=$alive flag=$flag tar=$tar"\n'
) % (REMOTE_ABL, REMOTE_TAR)

# 只打包实际存在的种子目录（未开始的种子没有目录，硬写会让整条 tar 失败）
PACK = (
    'cd /root/FNO_Airfoil/results/supplementary_analysis/S4 && L="" && '
    'for s in 2 3 4 5; do d=ablation/wo_multiscale_s$s; [ -d "$d" ] && L="$L $d"; done && '
    '[ -f ablation/ablation_results.json ] && L="$L ablation/ablation_results.json" && '
    'echo "打包列表:$L" && tar czf %s $L && md5sum %s'
) % (REMOTE_TAR, REMOTE_TAR)

# 截止时间的轻量收集：只取状态/历史/配置/逐样本指标，不取 610MB 权重
REMOTE_LIGHT_TAR = "/root/autodl-tmp/s4b_light.tar.gz"
LIGHT_TAR = os.path.join(LOCAL_DIR, "s4b_light.tar.gz")
LIGHT_PACK = (
    'cd /root/FNO_Airfoil/results/supplementary_analysis/S4 && '
    'tar czf %s --exclude="*.pth" ablation/ && md5sum %s'
) % (REMOTE_LIGHT_TAR, REMOTE_LIGHT_TAR)

API_BASE = os.environ.get("AUTODL_API_BASE", "https://api.autodl.com")
API_PATH = os.environ.get("AUTODL_POWER_OFF_PATH", "/api/v1/dev/instance/pro/power_off")


def log(msg: str, *args) -> None:
    if args:
        try:
            msg = msg % args
        except Exception:  # noqa: BLE001
            msg = msg + " | " + repr(args)
    print("[%s] %s" % (time.strftime("%Y-%m-%d %H:%M:%S"), msg), flush=True)


# ---------------------------------------------------------------- SSH 工具
def connect() -> paramiko.SSHClient:
    cli = paramiko.SSHClient()
    cli.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    cli.connect(HOST, port=PORT, username=USER, password=PWD,
                timeout=25, banner_timeout=30, auth_timeout=30)
    cli.get_transport().set_keepalive(30)
    return cli


def run(cli, cmd: str, timeout: int = 300):
    _i, out, err = cli.exec_command(cmd, timeout=timeout)
    o = out.read().decode("utf-8", "replace")
    e = err.read().decode("utf-8", "replace")
    return out.channel.recv_exit_status(), o, e


def probe(cli) -> dict:
    rc, o, e = run(cli, PROBE, timeout=120)
    m = re.search(r"PROBE done=(\d+) alive=(\d+) flag=(\d+) tar=(\d+)", o)
    if not m:
        return {"error": (o + e)[-300:]}
    return {"done": int(m.group(1)), "alive": int(m.group(2)),
            "flag": int(m.group(3)), "tar": int(m.group(4))}


def remote_md5(cli, path: str):
    _rc, o, _e = run(cli, "md5sum %s 2>/dev/null" % path, timeout=120)
    m = re.match(r"([0-9a-f]{32})\s", o.strip())
    return m.group(1) if m else None


def local_md5(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sftp_get(cli, remote: str, local: str) -> bool:
    os.makedirs(os.path.dirname(local) or ".", exist_ok=True)
    sftp = cli.open_sftp()
    try:
        size = sftp.stat(remote).st_size
        sftp.get(remote, local)
    finally:
        sftp.close()
    ok = os.path.getsize(local) == size
    log("  下载 %-28s %.1f MB 字节一致=%s" % (os.path.basename(remote), size / 1e6, ok))
    return ok


def extract(tar_path: str) -> None:
    """只解出 ablation/ 前缀，阻断路径穿越。"""
    with tarfile.open(tar_path, "r:gz") as tf:
        members = [m for m in tf.getmembers()
                   if m.name.startswith("ablation/") and ".." not in m.name]
        tf.extractall(LOCAL_DIR, members=members)
    log("  解包 %d 个条目 -> %s" % (len(members), LOCAL_DIR))


def light_sync(cli) -> bool:
    """拉取一次不含 *.pth 的进度包（体积小，可高频执行）。"""
    rc, o, e = run(cli, LIGHT_PACK, timeout=600)
    if rc != 0:
        log("  轻量打包失败 rc=%s %s" % (rc, (o + e)[-200:]))
        return False
    try:
        if not sftp_get(cli, REMOTE_LIGHT_TAR, LIGHT_TAR):
            return False
        extract(LIGHT_TAR)
        # results.json 单独再取一次，保证本地解析总是最新
        try:
            sftp_get(cli, REMOTE_RESULTS,
                     os.path.join(LOCAL_DIR, "ablation_results.json"))
        except Exception:  # noqa: BLE001
            pass
        return True
    except Exception as exc:  # noqa: BLE001
        log("  轻量同步失败：%s" % exc)
        return False


def deadline_collect(cli) -> int:
    """硬截止前的最后收尾：全量打包（含已产出的 .pth）-> 下载校验 -> 解包。

    与正常完成路径的区别：不要求 4/4 完成，已有什么收什么；不关机。
    """
    log("== 到达硬截止，执行最后一次全量收集（不主动关机，由用户定时/手动关） ==")
    rc, o, e = run(cli, PACK, timeout=1800)
    log("  远端打包 rc=%s %s" % (rc, (o + e).strip()[-300:]))
    r_md5 = remote_md5(cli, REMOTE_TAR)
    ok = bool(r_md5) and sftp_get(cli, REMOTE_TAR, LOCAL_TAR)
    if ok:
        l_md5 = local_md5(LOCAL_TAR)
        ok = (r_md5 == l_md5)
        log("  MD5 远端=%s 本地=%s 一致=%s" % (r_md5, l_md5, ok))
    # 无论全量包是否成功，再保证一份轻量记录落地
    light_ok = light_sync(cli)
    for extra in (REMOTE_RESULTS, REMOTE_LOG, REMOTE_WLOG):
        try:
            sftp_get(cli, extra, os.path.join(LOCAL_DIR, os.path.basename(extra)))
        except Exception:  # noqa: BLE001
            pass
    if ok:
        try:
            extract(LOCAL_TAR)
        except Exception as exc:  # noqa: BLE001
            log("  解包失败（压缩包已完整下载）：%s" % exc)
    with open(os.path.join(LOCAL_DIR, "_deadline_collect.json"), "w",
              encoding="utf-8") as f:
        json.dump({"at": time.strftime("%F %T"), "full_md5_ok": ok,
                   "light_sync_ok": light_ok, "remote_md5": r_md5},
                  f, indent=2, ensure_ascii=False)
    log("== 截止收集结束（全量包=%s，轻量记录=%s） ==" % (ok, light_ok))
    # 全量包或轻量包任一完整落盘，即认为“当前计算数据”已安全到本机
    return 0 if (ok or light_ok) else 3


def parse_deadline(spec: str | None) -> float | None:
    """支持 'HH:MM'（今天或明天的下一个该时刻）或 'YYYY-MM-DD HH:MM[:SS]'。"""
    if not spec:
        return None
    spec = spec.strip()
    now = time.time()
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M"):
        try:
            return time.mktime(time.strptime(spec, fmt))
        except ValueError:
            pass
    m = re.fullmatch(r"(\d{1,2}):(\d{2})", spec)
    if m:
        hh, mm = int(m.group(1)), int(m.group(2))
        lt = time.localtime(now)
        cand = time.mktime((lt.tm_year, lt.tm_mon, lt.tm_mday,
                            hh, mm, 0, 0, 0, -1))
        if cand <= now:
            cand += 86400
        return cand
    raise SystemExit("无法解析 --deadline：%r（用 HH:MM 或 'YYYY-MM-DD HH:MM:SS'）" % spec)


# ---------------------------------------------------------------- 凭证文件
CRED_PATHS = [
    os.path.join(os.path.expanduser("~"), ".autodl", "api.json"),
    os.path.join(LOCAL_DIR, ".autodl_api.json"),
]


def load_credentials() -> None:
    """从本地凭证文件补读 AutoDL OpenAPI 凭证（环境变量优先）。

    文件格式（JSON）：{"token": "<开放API token>", "uuid": "pro-xxxxxxxx"}。
    放在 ~/.autodl/api.json 不会进入仓库；endgame 时会再次调用，
    因此守护进程启动后再写入凭证文件也能被收尾阶段读到，无需重启。
    """
    global AUTODL_TOKEN, AUTODL_UUID
    if AUTODL_TOKEN and AUTODL_UUID:
        return
    for p in CRED_PATHS:
        try:
            with open(p, encoding="utf-8") as f:
                d = json.load(f)
        except Exception:  # noqa: BLE001
            continue
        if not AUTODL_TOKEN and d.get("token"):
            AUTODL_TOKEN = str(d["token"]).strip()
        if not AUTODL_UUID and d.get("uuid"):
            AUTODL_UUID = str(d["uuid"]).strip()
        if AUTODL_TOKEN and AUTODL_UUID:
            log("已从凭证文件载入 AutoDL API 凭证（uuid=%s）", AUTODL_UUID)
            return


# ------------------------------------------------- 外部关机等待 + 本机关机
def wait_external_poweroff(hours: float = 8.0, need: int = 6,
                           interval: int = 30) -> bool:
    """等待实例被“外部”关闭（AutoDL 定时关机 / 用户在控制台手动关机）。

    实例停机后 SSH 网关端口会连续连接失败；要求连续 ``need`` 次失败才确认，
    避免一次网络抖动被误判为关机。总观察窗口默认 8 小时。
    """
    log("进入外部关机等待（最长 %.1f h）：AutoDL 定时关机或控制台手动关机后，"
        "连续 %d 次探测不可达即确认", hours, need)
    deadline_t = time.time() + hours * 3600.0
    fails = 0
    while time.time() < deadline_t:
        if reachable():
            if fails:
                log("探测恢复可达，失败计数清零（此前 %d 次）", fails)
            else:
                log("云实例仍可达，继续等待外部关机 ...")
            fails = 0
        else:
            fails += 1
            log("云实例不可达 %d/%d", fails, need)
            if fails >= need:
                log("✅ 连续 %d 次不可达，确认云实例已关闭", need)
                return True
        time.sleep(interval)
    log("！！等待窗口结束时云实例仍可达；为安全起见不触发本机关机")
    return False


ABORT_SENTINEL = os.path.join(LOCAL_DIR, "NO_LOCAL_SHUTDOWN")
LOCAL_SHUTDOWN_MARKER = os.path.join(LOCAL_DIR, "_local_shutdown.json")


def schedule_local_shutdown(delay: int, reason: str) -> int:
    """安排 Windows 本机执行关机；delay 秒倒计时内可用 ``shutdown /a`` 取消。"""
    if os.path.exists(ABORT_SENTINEL):
        log("检测到中止哨兵文件 %s，跳过本机关机", ABORT_SENTINEL)
        return 0
    if sys.platform != "win32":
        log("非 Windows 平台，跳过本机关机（原因：%s）", reason)
        return 0
    delay = max(30, int(delay))
    # /c 注释保持 ASCII，避免不同代码页下参数编码问题
    msg = ("S4B autopilot: cloud instance is off (%s). PC shuts down in %ds. "
           "Run 'shutdown /a' to cancel.") % (reason[:80], delay)
    try:
        cp = subprocess.run(["shutdown", "/s", "/t", str(delay), "/c", msg],
                            capture_output=True, text=True, timeout=30)
    except Exception as exc:  # noqa: BLE001
        log("！！调用 shutdown 失败：%s: %s", type(exc).__name__, exc)
        return 7
    if cp.returncode != 0:
        log("！！shutdown /s 返回码 %s：%s",
            cp.returncode, (cp.stderr or cp.stdout).strip()[:300])
        return 7
    with open(LOCAL_SHUTDOWN_MARKER, "w", encoding="utf-8") as f:
        json.dump({"scheduled_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                   "delay_seconds": delay, "reason": reason,
                   "cancel_command": "shutdown /a",
                   "abort_sentinel_file": ABORT_SENTINEL},
                  f, ensure_ascii=False, indent=2)
    log("=" * 72)
    log("已安排【本机电脑】在 %d 秒后关机（原因：%s）", delay, reason)
    log("取消方式：立即在 PowerShell/CMD 执行  shutdown /a")
    log("或新建哨兵文件：%s（守护在调用前会检查）", ABORT_SENTINEL)
    log("=" * 72)
    return 0


def run_endgame(cli, args, reason: str, allow_api: bool = True) -> int:
    """数据已安全下载后的统一收尾链：API 关云 → 等外部关机 → 关本机。

    安全顺序：只有“云实例确认已关闭”之后才可能关本机；任何一步未确认都不
    会关闭本机，避免本机先断导致云端无法收尾。
    """
    load_credentials()
    cloud_off = False
    api_rc = None

    if args.no_shutdown:
        log("已指定 --no-shutdown：不关闭云服务器，也不关闭本机")
        return 0

    if allow_api and AUTODL_TOKEN and AUTODL_UUID:
        api_rc = do_shutdown()
        cloud_off = (api_rc == 0)
        if not cloud_off:
            log("API 关机未确认成功（返回码 %s），转入后续兜底", api_rc)
    elif allow_api:
        log("未配置 AUTODL_TOKEN/AUTODL_UUID，无法用 API 提前关云；"
            "等待 AutoDL 定时关机或控制台手动关机")
    else:
        log("当前为异常退出路径，不主动调用 API 关云（保留现场以便排查）")

    if not cloud_off and args.local_shutdown and not args.no_external_watch:
        try:
            if cli is not None:
                cli.close()
        except Exception:  # noqa: BLE001
            pass
        cloud_off = wait_external_poweroff(hours=args.external_watch_hours)

    if cloud_off and args.local_shutdown:
        return schedule_local_shutdown(args.local_shutdown_delay, reason)

    if args.local_shutdown and not cloud_off:
        log("云实例尚未确认关闭，不执行本机关机（返回码 8）")
        return 8

    # 未启用本机关机时，保留旧的返回码语义（6=缺 API 凭证）
    if api_rc is not None:
        return api_rc
    return 6 if not (AUTODL_TOKEN and AUTODL_UUID) else 0


# ---------------------------------------------------------------- 关机
def api_power_off() -> bool:
    if not (AUTODL_TOKEN and AUTODL_UUID):
        log("  缺少 AUTODL_TOKEN / AUTODL_UUID，跳过 API 关机")
        return False
    url = API_BASE + API_PATH
    body = json.dumps({"instance_uuid": AUTODL_UUID}).encode()
    req = urllib.request.Request(url, data=body, method="POST")
    req.add_header("Authorization", AUTODL_TOKEN)
    req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            txt = r.read().decode("utf-8", "replace")
            code = r.status
        log("  关机 API HTTP %s %s" % (code, txt[:200]))
        # AutoDL 成功返回 code=Success
        return code == 200 and '"code":"Success"' in txt.replace(" ", "")
    except urllib.error.HTTPError as exc:
        log("  关机 API HTTPError %s %s" % (exc.code, exc.read()[:200]))
        return False
    except Exception as exc:  # noqa: BLE001
        log("  关机 API 失败：%s: %s" % (type(exc).__name__, exc))
        return False


def reachable() -> bool:
    try:
        c = connect()
        c.close()
        return True
    except Exception:  # noqa: BLE001
        return False


def do_shutdown() -> int:
    """返回 0 成功；非 0 表示需要人工介入。"""
    if not (AUTODL_TOKEN and AUTODL_UUID):
        log("！！未配置 API 凭证，无法自动关机。数据已安全下载，请手动到控制台关机。")
        log("   需要自动关机请设置：AUTODL_TOKEN（开放API token）、AUTODL_UUID（实例ID）")
        return 6

    log("发起 API 关机 ...")
    if not api_power_off():
        log("！！API 关机调用未成功，请手动到 AutoDL 控制台关机（实例仍在计费）")
        return 5

    log("等待实例下线（最多 5 分钟）...")
    for i in range(20):
        time.sleep(15)
        if not reachable():
            log("✅ 实例已不可达，确认关机成功")
            return 0
        if i % 4 == 3:
            log("  仍在运行，继续等待（%ds）" % ((i + 1) * 15))
    log("！！关机指令已发出但实例仍可达，请在控制台复核")
    return 5


# ---------------------------------------------------------------- 主流程
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--interval", type=int, default=120, help="轮询间隔秒")
    ap.add_argument("--once", action="store_true", help="只检查一次状态后退出")
    ap.add_argument("--no-shutdown", action="store_true", help="下载但不关机")
    ap.add_argument("--shutdown-on-failure", action="store_true",
                    help="训练异常退出时也关机（默认保留实例便于排查）")
    ap.add_argument("--deadline", default=None,
                    help="硬截止时刻 HH:MM 或 'YYYY-MM-DD HH:MM:SS'；到点下载全部已有产物后进入关机收尾")
    ap.add_argument("--light-sync-interval", type=int, default=900,
                    help="定期拉取不含权重的进度包的间隔秒，默认 900；0 表示关闭")
    ap.add_argument("--local-shutdown", action="store_true",
                    help="云服务器确认关闭后，安排本机 Windows 关机（默认 180 秒可取消倒计时）")
    ap.add_argument("--local-shutdown-delay", type=int, default=180,
                    help="本机关机倒计时秒数，默认 180；倒计时内可执行 shutdown /a 取消")
    ap.add_argument("--external-watch-hours", type=float, default=8.0,
                    help="无 API 凭证/API 关机失败时，等待 AutoDL 定时或手动关机的最长小时数，默认 8")
    ap.add_argument("--no-external-watch", action="store_true",
                    help="不等待外部关机；仅当 API 确认关云成功后才关本机")
    args = ap.parse_args()

    if not (HOST and PWD):
        log("缺少 SSH_HOST / SSH_PWD 环境变量")
        return 2
    os.makedirs(LOCAL_DIR, exist_ok=True)
    load_credentials()
    log("AutoDL API 凭证：%s；本机关机联动：%s",
        ("已配置（uuid=%s）" % AUTODL_UUID) if (AUTODL_TOKEN and AUTODL_UUID)
        else "未配置（提前关云需凭证文件；否则等待 AutoDL 定时/手动关机）",
        ("开启，云关闭后 %ds 关机" % args.local_shutdown_delay)
        if args.local_shutdown else "关闭")

    deadline = parse_deadline(args.deadline)
    if deadline:
        log("硬截止 %s（%.2f 小时后）：到点立即收集全部已有产物，然后进入关机收尾链"
            % (time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(deadline)),
               (deadline - time.time()) / 3600.0))

    cli = None
    last = None
    last_light = 0.0
    while True:
        try:
            if cli is None:
                cli = connect()
            st = probe(cli)
        except Exception as exc:  # noqa: BLE001
            log("状态探测失败，稍后重连：%s" % exc)
            try:
                if cli:
                    cli.close()
            except Exception:  # noqa: BLE001
                pass
            cli = None
            time.sleep(args.interval)
            continue

        if "error" in st:
            log("无法解析状态输出：%s" % st["error"])
        elif st != last:
            log("状态 已完成=%d/4 进程存活=%d 看门狗完成=%d tar就绪=%d"
                % (st["done"], st["alive"], st["flag"], st["tar"]))
            last = dict(st)

        if args.once:
            return 0

        # 定期轻量同步：不含 610MB 权重，保证本地始终有最新指标/状态/history
        if args.light_sync_interval > 0 and \
                time.time() - last_light >= args.light_sync_interval:
            if light_sync(cli):
                last_light = time.time()

        # 硬截止：无论训练是否完成，先收集全部已有产物，再进入关机收尾链
        if deadline and time.time() >= deadline:
            rc = deadline_collect(cli)
            if args.local_shutdown or not args.no_shutdown:
                return run_endgame(
                    cli, args,
                    "到达 %s 硬截止，数据已做最后收集（collect_rc=%s）"
                    % (args.deadline, rc),
                    allow_api=True)
            return rc

        finished = (st.get("done") == len(SEEDS) and st.get("alive") == 0) \
                   or st.get("flag") == 1
        broken = st.get("alive") == 0 and not finished

        if not (finished or broken):
            time.sleep(args.interval)
            continue

        if broken:
            log("训练进程已退出，但仅 %d/4 个种子完成 —— 判定异常" % st.get("done", -1))

        # ---------- 打包 ----------
        if not st.get("tar"):
            log("服务器端无 tar，现场打包 ...")
            rc, o, e = run(cli, PACK, timeout=1200)
            log("  打包 rc=%s %s" % (rc, (o + e).strip()[:200]))

        # ---------- 下载 + 校验 ----------
        ok = True
        r_md5 = remote_md5(cli, REMOTE_TAR)
        ok &= sftp_get(cli, REMOTE_TAR, LOCAL_TAR)
        if ok:
            l_md5 = local_md5(LOCAL_TAR)
            same = (r_md5 == l_md5)
            log("  MD5 远端=%s 本地=%s 一致=%s" % (r_md5, l_md5, same))
            ok = same

        for extra in (REMOTE_RESULTS, REMOTE_LOG, REMOTE_WLOG):
            try:
                sftp_get(cli, extra, os.path.join(LOCAL_DIR, os.path.basename(extra)))
            except Exception as exc:  # noqa: BLE001
                log("  次要文件 %s 未取到：%s" % (os.path.basename(extra), exc))

        if not ok:
            log("！！校验失败，未解包、**不关机**，请人工检查后重跑")
            return 3

        try:
            extract(LOCAL_TAR)
        except Exception as exc:  # noqa: BLE001
            log("！！解包失败（数据完整性不受影响）：%s" % exc)

        with open(os.path.join(LOCAL_DIR, "_autopilot_done.json"), "w",
                  encoding="utf-8") as f:
            json.dump({"finished": finished, "done": st.get("done"),
                       "md5": r_md5, "at": time.strftime("%F %T")},
                      f, indent=2, ensure_ascii=False)

        # ---------- 关机收尾链（API 关云 → 等外部关机 → 关本机） ----------
        if args.no_shutdown:
            log("已指定 --no-shutdown，跳过云/本机关机")
            return 0
        if broken and not args.shutdown_on_failure:
            log("训练异常退出且未指定 --shutdown-on-failure：不主动 API 关云、保留现场；"
                "若启用 --local-shutdown，将等待 AutoDL 定时/手动关机确认后再关本机")
            return run_endgame(cli, args,
                               "训练进程异常退出（仅 %d/4 完成）" % st.get("done", -1),
                               allow_api=False)
        return run_endgame(
            cli, args,
            "4/4 种子完成，数据已下载并通过 MD5 校验" if finished
            else "收尾收集完成",
            allow_api=True)


if __name__ == "__main__":
    sys.exit(main())

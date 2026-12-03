"""Launch a loopback-only INC-200 browser demo with a fresh temporary database."""
import argparse
import hashlib
import hmac
import json
import os
from pathlib import Path
import secrets
import sys
import tempfile
import time
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

PAGE = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>INC-200 快照核验演示</title>
<style>
body{font:16px/1.6 system-ui,sans-serif;max-width:650px;margin:36px auto;padding:0 16px}
button{font:inherit;padding:6px 12px;margin:4px} output{display:block;padding:8px 0}
</style>
<h1>INC-200 快照核验演示</h1>
<p>先以研发运维身份提交告警快照核验，再以主管身份打开待复核单。保持详情页打开，从这里补传 CMDB 发布流水。</p>
<button data-user="operator">以研发运维身份打开</button>
<button data-user="reviewer">以主管身份打开</button>
<p><button data-event="late">补传 CMDB 发布流水</button>
<button data-event="old">发送旧版本</button></p>
<output aria-live="polite"></output>
<script>
async function post(url, data) {
  const res = await fetch(url, {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(data)});
  const body = await res.json();
  if (!res.ok) throw new Error(body.detail || "操作失败");
  return body;
}
const messages = {applied:"CMDB 事件已接收", duplicate:"重复事件已忽略", ignored_old_version:"旧版本已忽略"};
for (const button of document.querySelectorAll("button")) {
  button.onclick = async () => {
    button.disabled = true;
    const status = document.querySelector("output");
    try {
      if (button.dataset.user) {
        const data = await post("/demo/login", {identity:button.dataset.user});
        localStorage.setItem("ops_access_token", data.access_token);
        location.href = "/incident-center?incident=INC-200&cluster=AZ1";
      } else {
        const data = await post("/demo/evidence", {event:button.dataset.event});
        status.textContent = messages[data.status] + (data.case_rechecked ? "，INC-200 已重新核查" : "");
      }
    } catch (error) { status.textContent = error.message; }
    finally { button.disabled = false; }
  };
}
</script></html>"""


def build_app(port, key, *, mixed=False):
    from typing import Literal

    from fastapi import FastAPI, HTTPException
    from fastapi.middleware.trustedhost import TrustedHostMiddleware
    from fastapi.responses import FileResponse, HTMLResponse
    from pydantic import BaseModel

    import snapshot_verify as incidents
    from auth import CurrentUser, User, create_access_token
    from verification_api import router

    app = FastAPI()
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1"])
    app.include_router(router)
    operator = User("pay-dev", "演示研发", "pay", frozenset({"operator"}))
    reviewer = User("pay-lead", "演示主管", "pay", frozenset({"approver"}))

    class DemoLogin(BaseModel):
        identity: Literal["operator", "reviewer"]

    class DemoEvidence(BaseModel):
        event: Literal["late", "old"]

    @app.get("/", response_class=HTMLResponse)
    def home():
        if mixed:
            return FileResponse(ROOT / "scripts" / "mixed_demo.html")
        return PAGE

    @app.get("/incident-center")
    def incident_center():
        return FileResponse(ROOT / "incident_center.html")

    @app.get("/auth/me")
    def current_user(user: CurrentUser):
        return {
            "username": user.username,
            "display_name": user.display_name,
            "tenant_id": user.tenant_id,
            "roles": sorted(user.roles),
        }

    @app.post("/demo/login")
    def demo_login(body: DemoLogin):
        return {"access_token": create_access_token(operator if body.identity == "operator" else reviewer)}

    @app.post("/demo/evidence")
    def demo_evidence(body: DemoEvidence):
        records = incidents.inspect(operator, "INC-200")["evidence"]
        monitoring = next(row for row in records if row["source"] == "monitoring")
        if body.event == "late":
            event = {
                "event_id": "demo-inc200-new",
                "incident_id": "INC-200",
                "source_version": 2,
                "record_id": "cmdb-inc200",
                "status": "recovered",
                "deploy_ref": monitoring["deploy_ref"],
                "recovered_at": monitoring["recovered_at"],
            }
        else:
            event = {
                "event_id": "demo-inc200-old",
                "incident_id": "INC-200",
                "source_version": 1,
                "record_id": "cmdb-inc200-old",
                "status": "degraded",
            }
        raw = json.dumps(event, separators=(",", ":")).encode("utf-8")
        stamp = str(int(time.time()))
        signature = hmac.new(key.encode(), f"pay.{stamp}.".encode() + raw, hashlib.sha256).hexdigest()
        req = Request(
            f"http://127.0.0.1:{port}/cmdb-evidence/pay/webhook",
            data=raw,
            headers={
                "Content-Type": "application/json",
                "X-Ops-Timestamp": stamp,
                "X-Ops-Signature": signature,
            },
        )
        try:
            with build_opener(ProxyHandler({})).open(req, timeout=5) as response:
                return json.load(response)
        except HTTPError as exc:
            raise HTTPException(exc.code, "演示回调被拒绝") from exc
        except OSError as exc:
            raise HTTPException(502, "无法连接本地演示回调") from exc

    if mixed:
        from scripts.mixed_demo import install
        install(app)
    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--mixed", action="store_true", help="Run the offline mixed-task browser replay")
    args = parser.parse_args()
    if not 1024 <= args.port <= 65535:
        parser.error("--port must be between 1024 and 65535")
    import uvicorn

    with tempfile.TemporaryDirectory(prefix="ops-inc200-demo-") as folder:
        key = secrets.token_urlsafe(32)
        os.environ.update(
            AGENT_DATA_DIR=folder,
            AUTH_SECRET=secrets.token_urlsafe(32),
            OPS_CMDB_KEYS=json.dumps({"pay": key}),
        )
        if args.mixed:
            os.environ.update(LANGSMITH_TRACING="false", LANGCHAIN_TRACING_V2="false")
        import db
        import tickets
        import snapshot_verify as incidents

        try:
            tickets.init_tickets_table()
            incidents.seed_demo()
            if args.mixed:
                import services
                services.init_service_db()
            app = build_app(args.port, key, mixed=args.mixed)
            uvicorn.run(app, host="127.0.0.1", port=args.port)
        finally:
            db.release_all()


if __name__ == "__main__":
    main()

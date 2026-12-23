# ============================================================
# LIVE FEDERATED LEARNING CLIENT (one per device / per online app)
#
# Local:  python -m streamlit run live_client.py -- --server http://192.168.x.x:8000 --name "Client A"
# Online: client_1_app.py / client_2_app.py on Streamlit Cloud (server address in secrets)
#
# Two models are trained: SENTIMENT (Positive/Negative) and CAPITAL (16 categories).
# Steps shown on screen:
#   1. Download the global models from the server
#   2. Write your own messages with their sentiment + capital (they stay on this client)
#   3. Train locally
#   4. Send only the weight update to the server
#   5. Download the new global models and see what the other client taught them
# ============================================================
import argparse
import http.client
import json
import os
import sys
import time
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import streamlit as st

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))          # project root: youth_capital_mapping (optional)
from fl_common import CLASSES, capital_features, features, from_bytes, make_model, to_bytes  # noqa: E402


def _secret(key, default=""):
    try:
        return st.secrets.get(key, os.environ.get(key, default))
    except Exception:          # no secrets.toml
        return os.environ.get(key, default)


def run_client(default_name="Client A", default_server=None):
    """The whole client app. client_1_app.py / client_2_app.py call this with their own name."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", default=None)
    ap.add_argument("--name", default=None)
    args, _ = ap.parse_known_args()

    st.set_page_config(page_title=f"FL {args.name or default_name}", page_icon="📱", layout="wide")
    # Colours come from .streamlit/config.toml (dark theme, dark-blue sidebar). The CSS
    # below only styles the step banners and status texts, with light colours on dark.
    st.markdown("""<style>
    .block-container{padding-top:1.6rem;max-width:1250px}
    .step{background:#1e293b;border-left:4px solid #38bdf8;border-radius:10px;padding:12px 16px;margin:12px 0 8px 0}
    .step b{color:#f1f5f9}
    .ok{color:#4ade80;font-weight:700}.warn{color:#fbbf24;font-weight:700}
    .pred{font-size:1.45rem;font-weight:800;color:#f8fafc}
    .muted{color:#94a3b8}
    </style>""", unsafe_allow_html=True)

    ss = st.session_state
    try:   # on Streamlit Cloud, without a FL_SERVER secret, use the public demo server
        on_cloud = ".streamlit.app" in (st.context.url or "")
    except Exception:
        on_cloud = False
    fallback = "https://fl-live-server.streamlit.app/api" if on_cloud else "http://127.0.0.1:8000"
    ss.setdefault("server", (args.server or default_server or _secret("FL_SERVER", fallback)).rstrip("/"))
    ss.setdefault("token", _secret("FL_TOKEN", ""))
    ss.setdefault("name", args.name or default_name)
    ss.setdefault("cid", None)
    ss.setdefault("cap_classes", [])
    ss.setdefault("global", None)        # downloaded global models
    ss.setdefault("local", None)         # locally trained models (not yet averaged)
    ss.setdefault("messages", [])        # [(text, sentiment, capital)] - NEVER sent to the server
    ss.setdefault("sent_for", None)
    ss.setdefault("events", [])
    ss.setdefault("probe", "blorp")
    ss.setdefault("probe_history", [])

    try:
        from youth_capital_mapping import youth_label
    except Exception:
        youth_label = None

    # ---------------- server calls ----------------
    class ServerError(Exception):
        pass

    def call(path, data=None, method="GET", raw=False, timeout=90, tries=3):
        # http.client keeps the connection alive (urllib's "Connection: close" makes
        # uvicorn on Windows reset some large downloads). https works for cloud servers.
        addr = ss.server.strip()
        u = urlparse(addr if "://" in addr else "http://" + addr)
        if not u.hostname:
            raise ServerError(f"Invalid server address: {ss.server!r} (example: http://192.168.1.5:8000)")
        conn_cls = http.client.HTTPSConnection if u.scheme == "https" else http.client.HTTPConnection
        port = u.port or (443 if u.scheme == "https" else 80)
        headers = {"Content-Type": "application/json"} if data is not None and not raw else {}
        if ss.token:
            headers["X-FL-Token"] = ss.token
        base = u.path.rstrip("/")
        if u.hostname.endswith(".streamlit.app"):
            # Streamlit Community Cloud serves the app's own routes under /~/+/
            # (plain /api is answered by the Cloud login page).
            if not base.startswith("/~/+"):
                base = "/~/+" + base
            if not base.endswith("/api"):
                base += "/api"
        full = base + path                         # e.g. /~/+/api + /status
        for attempt in range(tries):
            conn = conn_cls(u.hostname, port, timeout=timeout)
            try:
                conn.request(method, full, body=data, headers=headers)
                r = conn.getresponse()
                body = r.read()
                if r.status >= 400:
                    raise ServerError(f"{r.status}: {body.decode(errors='replace')}")
                if raw:
                    return body
                try:
                    return json.loads(body)
                except ValueError:
                    raise ServerError("the address did not answer like the FL server. Check the server "
                                      "address (Streamlit Cloud: https://<server-app>.streamlit.app/api) "
                                      "and that the server app is awake.") from None
            except (ConnectionError, http.client.HTTPException, TimeoutError, OSError):
                if attempt == tries - 1:
                    raise
                time.sleep(1)
            finally:
                conn.close()

    def post_json(path, obj):
        return call(path, json.dumps(obj).encode(), "POST")

    def event(msg):
        ss.events.insert(0, f"{time.strftime('%H:%M:%S')}  {msg}")

    def tell_server(status):
        try:
            post_json("/client_status", {"client_id": ss.cid, "status": status, "log": True})
        except Exception:
            pass

    def server_status():
        try:
            return call("/status", timeout=8, tries=1)
        except Exception:
            return None

    def cap_name(c):
        return f"{c} ({youth_label(c)})" if youth_label and youth_label(c) != c else c

    def predict(text, w):
        sp = make_model(w["s_coef"], w["s_int"]).predict_proba(features([text]))[0]
        cp = make_model(w["c_coef"], w["c_int"]).predict_proba(capital_features([text]))[0]
        top = np.argsort(cp)[::-1][:3]
        return (CLASSES[int(sp.argmax())], float(sp.max()), float(sp[1]),
                [(ss.cap_classes[i], float(cp[i])) for i in top])

    def record_probe(stage):
        w = ss.local or ss["global"]
        if w and ss.probe.strip():
            s, conf, pos, caps = predict(ss.probe, w)
            ss.probe_history.append({"stage": stage, "sentence": ss.probe, "sentiment": s,
                                     "P(Positive)": f"{pos * 100:.1f}%",
                                     "top capital": f"{caps[0][0]} ({caps[0][1] * 100:.1f}%)"})

    # ---------------- UI ----------------
    st.markdown(f"## 📱 Federated Learning Client: {ss.name}")
    st.caption("Your messages stay on this client. Only weight updates (numbers) are sent to the server. "
               "Two models learn together: sentiment and capital (16 categories).")

    with st.sidebar:
        st.markdown("### Connection")
        ss.server = st.text_input("Server address", ss.server).rstrip("/")
        ss.name = st.text_input("Client name", ss.name)
        ss.token = st.text_input("Server password (if any)", ss.token, type="password")
        if st.button("Connect to server", type="primary", disabled=ss.cid is not None):
            try:
                with st.spinner("Connecting (a sleeping cloud server can take up to a minute to wake)..."):
                    r = post_json("/join", {"name": ss.name})
                ss.cid, ss.cap_classes = r["client_id"], r["cap_classes"]
                event(f"Connected to {ss.server} as {ss.name}")
                st.rerun()
            except Exception as e:
                st.error(f"Cannot reach the server: {e}")
        if ss.cid:
            st.success(f"Connected ({ss.cid})")

    if not ss.cid:
        st.info("Check the server address in the sidebar and click **Connect to server**.")
        st.stop()

    status = server_status()
    gv = status["version"] if status else None
    have = ss["global"]["version"] if ss["global"] else None

    c1, c2 = st.columns([1.2, 1])
    with c1:
        # ---- STEP 1 ----
        st.markdown('<div class="step"><b>STEP 1 · Download the global models from the server</b></div>',
                    unsafe_allow_html=True)
        if gv is not None and have is not None and gv != have:
            st.markdown(f'<span class="warn">🔔 Global models v{gv} are available (you have v{have}).</span>',
                        unsafe_allow_html=True)
        if st.button("⬇️ Download global weights", type="primary", disabled=(have is not None and gv == have)):
            t0 = time.time()
            try:
                data = call(f"/global?client_id={ss.cid}", raw=True)
            except Exception as e:
                st.error(f"Download failed: {e}")
                st.stop()
            z = from_bytes(data)
            ss["global"] = {"s_coef": z["s_coef"].astype(np.float64), "s_int": z["s_int"].astype(np.float64),
                            "c_coef": z["c_coef"].astype(np.float64), "c_int": z["c_int"].astype(np.float64),
                            "version": int(z["version"])}
            ss.cap_classes = [str(c) for c in z["cap_classes"]]
            ss.local = None
            event(f"Server -> me: global models v{ss['global']['version']} "
                  f"({len(data) / 1e6:.1f} MB in {time.time() - t0:.1f}s)")
            record_probe(f"downloaded v{ss['global']['version']}")
            st.rerun()
        if have is not None:
            st.markdown(f'<span class="ok">✔ I have global models v{have}</span>', unsafe_allow_html=True)

        # ---- STEP 2 ----
        st.markdown('<div class="step"><b>STEP 2 · Write your own messages (they never leave this client)</b></div>',
                    unsafe_allow_html=True)
        with st.form("add_msg", clear_on_submit=True):
            txt = st.text_input("Message", placeholder="e.g. zorbly makes me so happy")
            a, b = st.columns([1, 1.6])
            lab = a.radio("Sentiment", CLASSES[::-1], horizontal=True)
            cap = b.selectbox("Capital", ss.cap_classes or ["(connect first)"], format_func=cap_name)
            if st.form_submit_button("➕ Add message", type="primary") and txt.strip() and ss.cap_classes:
                ss.messages.append((txt.strip(), lab, cap))
        if ss.messages:
            st.dataframe([{"#": i + 1, "message": t, "sentiment": l, "capital": c}
                          for i, (t, l, c) in enumerate(ss.messages)], hide_index=True, width="stretch")
            if st.button("Clear messages"):
                ss.messages = []
                st.rerun()

        # ---- STEP 3 ----
        st.markdown('<div class="step"><b>STEP 3 · Train locally (sentiment + capital)</b></div>',
                    unsafe_allow_html=True)
        e1, e2 = st.columns(2)
        epochs = e1.slider("Local epochs", 5, 60, 30)
        lr = e2.slider("Learning rate", 0.5, 4.0, 2.0, 0.5)
        can_train = ss["global"] is not None and len(ss.messages) > 0
        if st.button("🧠 Train locally", type="primary", disabled=not can_train):
            tell_server(f"training locally on {len(ss.messages)} messages")
            texts = [t for t, _, _ in ss.messages]
            ys = np.array([CLASSES.index(l) for _, l, _ in ss.messages])
            yc = np.array([ss.cap_classes.index(c) for _, _, c in ss.messages])
            Xs, Xc = features(texts), capital_features(texts)
            g = ss["global"]
            ms = make_model(g["s_coef"], g["s_int"], eta0=lr)
            mc = make_model(g["c_coef"], g["c_int"], eta0=lr)
            bar = st.progress(0.0, "training...")
            for ep in range(epochs):
                ms.partial_fit(Xs, ys)
                mc.partial_fit(Xc, yc)
                bar.progress((ep + 1) / epochs, f"epoch {ep + 1}/{epochs}")
            ss.local = {"s_coef": ms.coef_.ravel().copy(), "s_int": ms.intercept_.copy(),
                        "c_coef": mc.coef_.copy(), "c_int": mc.intercept_.copy(), "version": g["version"]}
            ch_s = int(np.count_nonzero(ss.local["s_coef"] - g["s_coef"]))
            ch_c = int(np.count_nonzero(ss.local["c_coef"] - g["c_coef"]))
            acc_s, acc_c = float((ms.predict(Xs) == ys).mean()), float((mc.predict(Xc) == yc).mean())
            event(f"Trained locally: {epochs} epochs on {len(texts)} messages, weights changed: "
                  f"{ch_s} sentiment + {ch_c} capital. On my messages: sentiment {acc_s * 100:.0f}%, "
                  f"capital {acc_c * 100:.0f}%")
            tell_server(f"trained locally ({ch_s + ch_c} weights changed)")
            record_probe("after my local training")
            st.rerun()
        if not can_train:
            st.caption("Download the models and add at least one message first.")

        # ---- STEP 4 ----
        st.markdown('<div class="step"><b>STEP 4 · Send ONLY the weight update to the server</b></div>',
                    unsafe_allow_html=True)
        if ss.local is not None:
            g, L = ss["global"], ss.local
            ds = L["s_coef"] - g["s_coef"]
            dc = L["c_coef"] - g["c_coef"]
            s_idx = np.flatnonzero(ds)
            c_row, c_col = np.nonzero(dc)
            st.write(f"Update to send: **{s_idx.size:,} sentiment + {c_row.size:,} capital weights** "
                     f"(positions + numbers). Messages sent: **0**.")
            with st.expander("Show exactly what will be sent"):
                rows = [{"model": "sentiment", "position": int(i), "change": f"{ds[i]:+.4f}"} for i in s_idx[:25]]
                rows += [{"model": f"capital: {ss.cap_classes[r]}", "position": int(c),
                          "change": f"{dc[r, c]:+.4f}"} for r, c in list(zip(c_row, c_col))[:25]]
                st.dataframe(rows, hide_index=True)
                st.caption("The server cannot turn these positions back into your words or messages.")
        already = ss.local is not None and ss.sent_for == ss.local["version"]
        if st.button("📤 Send update to server", type="primary", disabled=ss.local is None or already):
            g, L = ss["global"], ss.local
            ds, dc = L["s_coef"] - g["s_coef"], L["c_coef"] - g["c_coef"]
            s_idx = np.flatnonzero(ds)
            c_row, c_col = np.nonzero(dc)
            payload = to_bytes(s_idx=s_idx.astype(np.int32), s_val=ds[s_idx].astype(np.float32),
                               s_dint=L["s_int"] - g["s_int"],
                               c_row=c_row.astype(np.int16), c_col=c_col.astype(np.int32),
                               c_val=dc[c_row, c_col].astype(np.float32), c_dint=L["c_int"] - g["c_int"])
            try:
                r = json.loads(call(f"/update?client_id={ss.cid}&version={L['version']}&n={len(ss.messages)}",
                                    data=payload, method="POST", raw=True))
                ss.sent_for = L["version"]
                event(f"Me -> Server: weight update ({s_idx.size + c_row.size} weights, "
                      f"{len(payload) / 1e3:.1f} KB). Waiting for other clients ({r['pending']}/{r['min_clients']}).")
            except ServerError as e:
                st.error(str(e))
                st.stop()
            st.rerun()
        if already:
            st.info("Update sent. When the server has averaged all updates, go back to **STEP 1** "
                    "and download the new global models.")

        # ---- STEP 5 ----
        st.markdown('<div class="step"><b>STEP 5 · Test the models (watch them change after each round)</b></div>',
                    unsafe_allow_html=True)
        ss.probe = st.text_input("Test sentence", ss.probe)
        w = ss.local or ss["global"]
        if w and ss.probe.strip():
            s, conf, pos, caps = predict(ss.probe, w)
            which = "my local models (not averaged yet)" if ss.local else f"global models v{w['version']}"
            icon = "😊" if s == "Positive" else "😞"
            st.markdown(f'<div class="pred">{s.upper()} {icon} · {conf * 100:.1f}%</div>'
                        f'<div class="muted">using {which}</div>', unsafe_allow_html=True)
            st.markdown("**Top capitals:** " + " · ".join(f"{cap_name(c)} {p * 100:.1f}%" for c, p in caps))
            if st.button("📌 Record this prediction"):
                record_probe("manual")
        if ss.probe_history:
            st.dataframe(ss.probe_history[::-1], hide_index=True, width="stretch")

    with c2:
        @st.fragment(run_every=3)
        def live_panel():
            s = server_status()
            if not s:
                st.error("Server not reachable")
                return
            st.markdown(f"### 🖥️ Server: global models **v{s['version']}**")
            st.caption(f"Updates waiting this round: {s['pending']}/{s['min_clients']}")
            for c in s["clients"]:
                me = " (me)" if c["id"] == ss.cid else ""
                dot = "🟠" if c["pending"] else ("🟢" if c["online"] else "⚪")
                st.markdown(f"{dot} **{c['name']}{me}**: {c['status']}")
            mine = ss["global"]["version"] if ss["global"] else None
            if mine is not None and s["version"] != mine:
                st.warning(f"Global models v{s['version']} are ready: click **Download global weights** in STEP 1.")
            st.markdown("#### My activity")
            st.code("\n".join(ss.events[:12]) or "-", language=None, wrap_lines=True)
            st.markdown("#### Server log")
            st.code("\n".join(s["log"][:12]), language=None, wrap_lines=True)
        live_panel()


if __name__ == "__main__":
    run_client()

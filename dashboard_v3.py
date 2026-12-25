# ─────────────────────────────────────────────────────────────
# dashboard.py
#
# Run:  python -m streamlit run dashboard.py
#
# ROLES
#   Admin      : receives alert messages, sees ALL logs. Runs no scans. passcode: adminpass
#   Developer  : runs the CICIoT2023 scans (Check a Flow, Auto Demo) and
#                the response self-test. Sees only their OWN logs. passcode: developerpass, name: sumai
#   User       : uploads and scans their own file. Suspicious flows are
#                sent to the Admin as alert messages. Sees only OWN logs. passcode: userpass, name: sumaiya
#
# MODELS (v3, final system S2): robust ensemble = 0.6 x XGBoost + 0.4 x Random Forest
#              32 features (19 original + 10 extra CICIoT2023 columns + 3 engineered)
#              SHAP explanations come from the S2 XGBoost model
#              (files built by v3_step6_dashboard_files.py; data from v3_step1)
# ─────────────────────────────────────────────────────────────

import os
import json
import uuid
import ipaddress
import warnings
from datetime import datetime, timedelta

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import altair as alt

from v3_common import (V3, MODEL_DIR, META_FILE, RAW_FILE, Y_FILE, SPLIT_FILE,
                       ENGINEERED, model_input, make_features)

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
EVENTS_FILE = os.path.join(BASE_DIR, "nids_events.jsonl")     # shared log store
ENFORCE_LOG = os.path.join(BASE_DIR, "response_actions.log")  # dry-run text log
MAX_UPLOAD_ROWS = 200_000
MAX_LOGGED_PER_SCAN = 5_000

# Demo passcodes (blank = none). 
PASSCODES = {"Admin": "adminpass", "Developer": "developerpass", "User": "userpass"}

st.set_page_config(page_title="Robust NIDS Dashboard", page_icon="🛡️", layout="wide")

# ═════════════════════════════════════════════════════════════
# 1. RESPONSE RULES  (the one and only place they live)
# ═════════════════════════════════════════════════════════════
HIGH_THRESHOLD = 0.85
MEDIUM_THRESHOLD = 0.60

HIGH_ACTIONS = {
    "DDoS": "RATE LIMIT + BLOCK PROTOCOL",
    "DoS": "APPLY RATE LIMITING",
    "BruteForce": "LOCK ACCOUNT + BLOCK SOURCE IP",
    "Reconnaissance": "BLOCK PORT + REDIRECT TO HONEYPOT",
}


def decide_response(attack, confidence):
    """Return (tier, action, icon). Rule-based, not a model."""
    if attack == "Benign":
        return "BENIGN", "No action required", "🟢"
    if confidence >= HIGH_THRESHOLD:
        return "HIGH", HIGH_ACTIONS.get(attack, "ALERT ADMIN"), "🔴"
    if confidence >= MEDIUM_THRESHOLD:
        return "MEDIUM", "ALERT ADMIN + LOG FOR REVIEW", "🟡"
    return "LOW", "FLAG ONLY — NO ACTION", "🟠"


# ═════════════════════════════════════════════════════════════
# 2. DRY-RUN COMMANDS
# ═════════════════════════════════════════════════════════════
def clean_ip(value):
    try:
        return str(ipaddress.ip_address(str(value).strip()))
    except Exception:
        return None


def is_protected_ip(ip):
    try:
        a = ipaddress.ip_address(ip)
        return a.is_loopback or a.is_link_local or a.is_multicast or a.is_unspecified
    except Exception:
        return True


def build_commands(action, src_ip=None, proto="tcp"):
    """Build command TEXT only. Nothing is executed."""
    ip = clean_ip(src_ip) if src_ip else None
    if ip and is_protected_ip(ip):
        return [f"# SKIPPED: {ip} is a protected address (never blocked)"]
    ip_txt = ip if ip else "<SOURCE_IP>"
    p = (proto or "tcp").lower()
    if p not in ("tcp", "udp", "icmp"):
        p = "tcp"
    cmds = []
    if "RATE LIMIT" in action:
        cmds.append(f"iptables -A INPUT -s {ip_txt} -m limit --limit 100/second -j ACCEPT")
        cmds.append(f"iptables -A INPUT -s {ip_txt} -j DROP")
    if "BLOCK PROTOCOL" in action:
        cmds.append(f"iptables -A INPUT -p {p} -s {ip_txt} -j DROP")
        cmds.append(f'netsh advfirewall firewall add rule name="NIDS block {p}" dir=in action=block protocol={p} remoteip={ip_txt}')
    if "LOCK ACCOUNT" in action:
        cmds.append("usermod -L <ACCOUNT_NAME>      # Linux")
        cmds.append("net user <ACCOUNT_NAME> /active:no   # Windows")
    if "BLOCK SOURCE IP" in action:
        cmds.append(f"iptables -A INPUT -s {ip_txt} -j DROP")
    if "BLOCK PORT" in action:
        cmds.append(f"iptables -A INPUT -p tcp --dport <PORT> -s {ip_txt} -j DROP")
    if "HONEYPOT" in action:
        cmds.append(f"iptables -t nat -A PREROUTING -s {ip_txt} -j DNAT --to-destination <HONEYPOT_IP>")
    return cmds or ["# (no command needed)"]


# ═════════════════════════════════════════════════════════════
# 3. SHARED EVENT STORE  (one file, read by every role)
# ═════════════════════════════════════════════════════════════
EVENT_COLS = ["id", "time", "owner", "role", "source", "scan_id", "flow", "attack",
              "confidence", "tier", "action", "why", "src_ip", "commands", "mode",
              "alert", "status", "hidden_by"]


def new_scan_id():
    return uuid.uuid4().hex[:8]


def make_event(owner, role, source, scan_id, flow, attack, conf, why, src_ip=None, proto="tcp"):
    """Decide the response and build one log event (not saved yet)."""
    tier, action, icon = decide_response(attack, conf)
    cmds, mode, alert, status = [], "", False, ""
    if role == "Developer" and tier == "HIGH":
        cmds = build_commands(action, src_ip, proto)
        mode = "DRY-RUN"
    if role == "User" and tier in ("HIGH", "MEDIUM"):
        alert, status = True, "NEW"          # goes to the Admin inbox
    ev = {
        "id": uuid.uuid4().hex[:10], "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "owner": owner, "role": role, "source": source, "scan_id": scan_id, "flow": str(flow),
        "attack": attack, "confidence": round(float(conf), 4), "tier": tier, "action": action,
        "why": why, "src_ip": src_ip or "", "commands": " ; ".join(cmds), "mode": mode,
        "alert": alert, "status": status, "hidden_by": "",
    }
    return ev, tier, action, icon, cmds


def save_events(events):
    if not events:
        return
    with open(EVENTS_FILE, "a", encoding="utf-8") as f:
        for ev in events:
            f.write(json.dumps(ev) + "\n")
    try:
        with open(ENFORCE_LOG, "a", encoding="utf-8") as f:
            for ev in events:
                if ev["commands"]:
                    f.write(f"{ev['time']} | DRY-RUN | {ev['owner']} | flow={ev['flow']} | {ev['attack']} | "
                            f"{ev['tier']} | {ev['action']} | {ev['commands']}\n")
    except Exception:
        pass


def load_events():
    rows = []
    if os.path.exists(EVENTS_FILE):
        with open(EVENTS_FILE, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        rows.append(json.loads(line))
                    except Exception:
                        pass
    df = pd.DataFrame(rows)
    for c in EVENT_COLS:
        if c not in df.columns:
            df[c] = ""
    df["alert"] = df["alert"].apply(lambda v: v is True or str(v).lower() == "true").astype(bool)
    for c in EVENT_COLS:
        if c not in ("alert", "confidence"):
            df[c] = df[c].fillna("").astype(str)
    df["confidence"] = pd.to_numeric(df["confidence"], errors="coerce").fillna(0.0)
    return df[EVENT_COLS]


def rewrite_events(df):
    with open(EVENTS_FILE, "w", encoding="utf-8") as f:
        for _, r in df.iterrows():
            rec = {c: (bool(r[c]) if c == "alert" else r[c]) for c in EVENT_COLS}
            f.write(json.dumps(rec, default=str) + "\n")


# ── Deleting logs (each role has its own view) ──────────────
# "Deleting" a log hides it only from the person who deleted it.
#   - A User deleting their logs does NOT remove them from the Admin.
#   - A Developer deleting their logs does NOT remove them from the Admin.
#   - The Admin deleting logs removes them only from the Admin pages.
# A log is removed from the file for good only when BOTH its owner's
# role AND the Admin have deleted it (nobody can see it any more).
DELETE_CHOICES = {"Older than 7 days": 7, "Older than 30 days": 30, "All": 0}


def hidden_list(value):
    return [v for v in str(value).split(",") if v]


def visible_to(df, viewer):
    """Rows the viewer ('Developer', 'User' or 'Admin') has not deleted."""
    if df.empty:
        return df
    keep = ~df["hidden_by"].apply(lambda v: viewer in hidden_list(v))
    return df[keep]


def delete_logs(viewer, owner=None, days=0):
    """Hide logs for one viewer. owner=None means every owner (Admin)."""
    full = load_events()
    if full.empty:
        return 0
    mask = ~full["hidden_by"].apply(lambda v: viewer in hidden_list(v))
    if viewer != "Admin":
        mask &= (full["owner"] == owner) & (full["role"] == viewer)
    if days > 0:
        cutoff = (datetime.now() - timedelta(days=days)).strftime("%Y-%m-%d %H:%M:%S")
        mask &= full["time"] < cutoff
    n = int(mask.sum())
    full.loc[mask, "hidden_by"] = full.loc[mask, "hidden_by"].apply(
        lambda v: ",".join(hidden_list(v) + [viewer]))
    # remove for good when both the owner's role and the Admin deleted it
    gone = full.apply(lambda r: "Admin" in hidden_list(r["hidden_by"])
                      and r["role"] in hidden_list(r["hidden_by"]), axis=1)
    rewrite_events(full[~gone])
    return n


def delete_logs_box(viewer, owner=None):
    """The 'Delete old logs' panel, shown on each role's log page."""
    if viewer == "Admin":
        title = "🗑️ Delete old logs (Admin view only)"
        note = ("This removes the logs from the Admin pages only (inbox, logs, actions, overview). "
                "Users and Developers still see their own logs.")
    else:
        title = "🗑️ Delete my old logs"
        note = ("This removes the logs from your page only. "
                + ("The Admin still keeps a copy." if viewer == "User"
                   else "The Admin can still see them."))
    with st.expander(title):
        st.caption(note)
        choice = st.radio("Which logs?", list(DELETE_CHOICES), horizontal=True, key=f"delc_{viewer}")
        sure = st.checkbox("Yes, delete them", key=f"dels_{viewer}")
        if st.button("Delete", disabled=not sure, key=f"delb_{viewer}"):
            n = delete_logs(viewer, owner, DELETE_CHOICES[choice])
            st.session_state[f"delmsg_{viewer}"] = f"Deleted {n:,} log(s) from this page."
            st.rerun()
        msg = st.session_state.pop(f"delmsg_{viewer}", None)
        if msg:
            st.success(msg)


def pretty(df, cols):
    """Display copy: confidence as a percent."""
    d = df[cols].copy()
    if "confidence" in d.columns:
        conf = pd.to_numeric(df["confidence"], errors="coerce")
        s = (conf * 100).round(1).astype(str) + "%"
        s[df["attack"] == "-"] = ""
        d["confidence"] = s
    return d


# ═════════════════════════════════════════════════════════════
# 4. PLAIN-ENGLISH TEXT
# ═════════════════════════════════════════════════════════════
ATTACK_INFO = {
    "Benign": "Normal, harmless traffic.",
    "DDoS": "Many sources flood the target with traffic so it becomes unusable.",
    "DoS": "One source floods the target with traffic.",
    "BruteForce": "Someone repeatedly guesses passwords to break in.",
    "Reconnaissance": "Someone scans the network to find weak points before attacking.",
}
ACTION_PLAIN = {
    "RATE LIMIT + BLOCK PROTOCOL": "Slow the flood down and block that type of traffic.",
    "APPLY RATE LIMITING": "Throttle the single noisy source.",
    "LOCK ACCOUNT + BLOCK SOURCE IP": "Lock the attacked account and block the guesser's address.",
    "BLOCK PORT + REDIRECT TO HONEYPOT": "Close the scanned port and send the scanner to a decoy.",
    "ALERT ADMIN + LOG FOR REVIEW": "A human should look at this. Not sure enough to act alone.",
    "FLAG ONLY — NO ACTION": "Too uncertain. Just note it for later review.",
    "No action required": "Traffic looks normal.",
}
FEATURE_PLAIN = {
    "Protocol Type": "the type of protocol used", "Rate": "how fast packets were sent",
    "fin_flag_number": "connection-closing (FIN) signals", "syn_flag_number": "connection-opening (SYN) signals",
    "rst_flag_number": "connection-reset (RST) signals", "psh_flag_number": "push-data (PSH) signals",
    "ack_flag_number": "acknowledgement (ACK) signals", "HTTP": "HTTP web traffic", "HTTPS": "HTTPS web traffic",
    "DNS": "DNS lookups", "SSH": "SSH remote-login traffic", "TCP": "TCP protocol use", "UDP": "UDP protocol use",
    "ICMP": "ICMP (ping-type) traffic", "AVG": "average packet size", "IAT": "time gap between packets",
    "Variance": "how much packet sizes vary", "Number": "number of packets in the flow",
    "Tot size": "total bytes sent", "Rate_x_IAT": "packet rate combined with timing gaps",
    "syn_x_Rate": "SYN signals combined with packet rate", "IAT_div_AVG": "timing gaps relative to packet size",
    # extra v3 features
    "Header_Length": "length of the packet headers", "Time_To_Live": "packet time-to-live (TTL) value",
    "ack_count": "number of acknowledgement (ACK) packets", "IRC": "IRC chat traffic",
    "DHCP": "DHCP address-request traffic", "ARP": "ARP address-lookup traffic",
    "Tot sum": "total size of the packets", "Min": "smallest packet size",
    "Max": "largest packet size", "Std": "how much packet sizes vary (standard deviation)",
}
NEXT_STEP = {
    "HIGH": "The system is very sure, so it picks the automatic protection straight away.",
    "MEDIUM": "The system is fairly sure, but not enough to act alone. It asks a person to check first.",
    "LOW": "The system is not sure. It only makes a note, and nothing is done.",
    "BENIGN": "This looks like normal traffic, so nothing is done.",
}


def make_reasons(reasons):
    if not reasons:
        return "No explanation available for this flow."
    lines = []
    for n, (name, v) in enumerate(reasons):
        plain = FEATURE_PLAIN.get(name, name)
        plain = plain[0].upper() + plain[1:]
        how = "pointed towards this verdict" if v > 0 else "pointed against this verdict"
        rank = "Biggest clue" if n == 0 else ("Second clue" if n == 1 else "Third clue")
        lines.append(f"- **{rank}:** {plain} {how}.")
    return "\n".join(lines)


def reason_short(reasons):
    """One short plain-English line for the logs, e.g. 'Key clues: SYN signals and packet rate'."""
    if not reasons:
        return ""
    names = [FEATURE_PLAIN.get(n, n) for n, _ in reasons[:2]]
    return "Key clues: " + " and ".join(names)


# ═════════════════════════════════════════════════════════════
# 5. MODEL LOADING  (only Developer / User need these)
# ═════════════════════════════════════════════════════════════
@st.cache_resource(show_spinner="Loading models (first time takes a minute)...")
def load_core():
    ensemble = joblib.load(MODEL_DIR + "dashboard_ensemble.pkl")    # v3 final system (S2)
    meta = joblib.load(META_FILE)                                    # features, scaler, classes
    explainer = joblib.load(MODEL_DIR + "dashboard_shap.pkl")        # v3 SHAP (XGBoost)
    return ensemble, meta, explainer


@st.cache_resource(show_spinner="Building the SHAP heatmap (about 1 minute, only the first time)...")
def build_heatmap(per_class=400):
    """Average |SHAP| of each feature for each class, measured on test flows of that class.
    Calculated inside the dashboard the first time it is opened, then kept in memory."""
    _, _, y = load_testdata()
    n = len(all_features)
    rng = np.random.default_rng(42)
    M = np.zeros((len(CLASSES), n))
    for c in range(len(CLASSES)):
        pos = np.where(y == c)[0]
        pick = np.sort(rng.choice(pos, size=min(per_class, len(pos)), replace=False))
        sv = explainer.shap_values(test_features(pick))
        if isinstance(sv, list):
            a = np.asarray(sv[c])
        else:
            a = np.asarray(sv)
            if a.ndim == 3:
                a = a[:, :, c] if a.shape[1] == n else a[c]
        M[c] = np.abs(a).mean(axis=0)
    return M


def shap_heatmap_section(key):
    """Heatmap: how much each feature pushes the model towards each class."""
    if not st.toggle("Show the SHAP heatmap", key=f"hmon_{key}",
                     help="The first time, it takes about a minute to calculate."):
        st.caption("Turn on to see which features matter most for each class.")
        return
    M = build_heatmap()
    feats, classes, per_class = list(all_features), list(CLASSES), 400
    order = np.argsort(-M.mean(axis=0))
    show = st.radio("Show", ["Top 15 features", "All 32 features"], horizontal=True, key=f"hm_{key}")
    keep = order[:15] if show.startswith("Top") else order
    rows = [{"Feature": feats[j], "Meaning": FEATURE_PLAIN.get(feats[j], feats[j]),
             "Class": classes[c], "Importance": round(float(M[c, j]), 4)}
            for j in keep for c in range(len(classes))]
    df = pd.DataFrame(rows)
    chart = (alt.Chart(df).mark_rect().encode(
        x=alt.X("Class:N", title="Class", sort=list(classes), axis=alt.Axis(labelAngle=0)),
        y=alt.Y("Feature:N", title=None, sort=[feats[j] for j in keep],
                axis=alt.Axis(labelOverlap=False, labelLimit=200)),
        color=alt.Color("Importance:Q", scale=alt.Scale(scheme="orangered"),
                        title="Average |SHAP|"),
        tooltip=["Feature", "Meaning", "Class", "Importance"])
        .properties(height=26 * len(keep)))
    text = alt.Chart(df).mark_text(fontSize=10).encode(
        x=alt.X("Class:N", sort=list(classes)), y=alt.Y("Feature:N", sort=[feats[j] for j in keep]),
        text=alt.Text("Importance:Q", format=".2f"),
        color=alt.condition(alt.datum.Importance > float(M.max()) * 0.6, alt.value("white"), alt.value("black")))
    st.altair_chart(chart + text, use_container_width=True)
    st.caption(f"Darker = the feature pushed the S2 XGBoost model more strongly towards that class. "
               f"Measured on {per_class} test flows of each class. Hover a cell for the plain-English meaning.")
    st.write("**Top 3 features per class**")
    st.dataframe(pd.DataFrame({"Class": classes,
                               "Top 3 features": [", ".join(feats[j] for j in np.argsort(-M[c])[:3])
                                                  for c in range(len(classes))]}),
                 hide_index=True, use_container_width=True)
    table = pd.DataFrame(M.T, index=feats, columns=classes).round(4)
    st.download_button("⬇️ Download heatmap numbers (CSV)", table.to_csv().encode(),
                       "shap_heatmap.csv", "text/csv", key=f"hmdl_{key}")


def attack_heatmap(att):
    """Simple heatmap: one row per person, one column per attack type, number = attacks found."""
    if att.empty:
        return
    att = att.assign(Person=att["owner"] + " (" + att["role"] + ")")
    table = pd.crosstab(att["Person"], att["attack"])          # every person x every attack type (0 if none)
    count_heatmap(table, "Person")
    st.caption("Each number is how many attacks were found in that person's scans. "
               "Darker red = more attacks; grey = none.")


@st.cache_resource(show_spinner="Loading CICIoT2023 test data...")
def load_testdata():
    """Raw test flows are read from disk only when needed (memory-mapped)."""
    X_raw = np.load(RAW_FILE, mmap_mode="r")
    test_idx = np.load(SPLIT_FILE)["test"]
    y_test = np.load(Y_FILE)[test_idx]
    return X_raw, test_idx, y_test


def test_features(positions):
    """Model input (scaled 32 features) for the given test-set positions."""
    X_raw, test_idx, _ = load_testdata()
    raw = np.asarray(X_raw[test_idx[np.asarray(positions)]], dtype=np.float32)
    return model_input(raw, meta, "extended").astype(float)


@st.cache_resource(show_spinner=False)
def build_class_index():
    _, _, y = load_testdata()
    classes = load_core()[1]["class_names"]
    return {name: np.where(y == i)[0][:500] for i, name in enumerate(classes)}


def predict_batch(X):
    proba = ensemble.predict_proba(X)
    cls = proba.argmax(axis=1)
    return cls, proba[np.arange(len(cls)), cls], proba


def shap_for_class(x_row, class_idx):
    """Shape-aware SHAP: returns a 1-D array (n_features,)."""
    sv = explainer.shap_values(x_row.reshape(1, -1))
    n = len(all_features)
    if isinstance(sv, list):
        return np.asarray(sv[class_idx])[0]
    arr = np.asarray(sv)
    if arr.ndim == 3:
        if arr.shape[1] == n:
            return arr[0, :, class_idx]
        if arr.shape[2] == n:
            return arr[0, class_idx, :]
    return arr.reshape(-1)[:n]


def top_reasons(x_row, class_idx, k=3):
    try:
        vals = shap_for_class(x_row, class_idx)
        order = np.argsort(-np.abs(vals))[:k]
        return [(all_features[i], float(vals[i])) for i in order]
    except Exception:
        return []


def prepare_uploaded(df):
    missing = [c for c in BASE_FEATURES if c not in df.columns]
    if missing:
        return None, None, f"Missing required columns: {', '.join(missing)}"
    raw = df[BASE_FEATURES].apply(pd.to_numeric, errors="coerce")
    raw = raw.replace([np.inf, -np.inf], np.nan)
    for col in raw.columns:
        if raw[col].nunique(dropna=True) <= 2:
            raw[col] = raw[col].fillna(0)
        else:
            m = raw[col].mean()
            raw[col] = raw[col].fillna(0 if pd.isna(m) else m)
    # Put the columns where the v3 pipeline expects them (other columns are not used)
    full = np.zeros((len(raw), len(meta["feature_cols"])), dtype=np.float32)
    for c in BASE_FEATURES:
        full[:, meta["cols"][c]] = raw[c].values
    X_unclipped = scaler.transform(make_features(full, meta["cols"], all_features))
    out_share = float(((X_unclipped < 0) | (X_unclipped > 1)).any(axis=1).mean())
    return model_input(full, meta, "extended").astype(float), out_share, None


def find_ip_column(df):
    for c in df.columns:
        if str(c).lower().replace(" ", "_") in ("src_ip", "source_ip", "srcip", "source", "ip_src", "src"):
            return c
    return None


def make_sample_csv(n=50):
    X_raw, test_idx, y_te = load_testdata()
    rng = np.random.RandomState(1)
    idx = np.sort(rng.choice(len(y_te), n, replace=False))
    rows = np.asarray(X_raw[test_idx[idx]], dtype=np.float32)
    raw = pd.DataFrame({c: rows[:, meta["cols"][c]] for c in BASE_FEATURES})
    raw["label"] = [CLASSES[int(v)] for v in y_te[idx]]
    raw["src_ip"] = [f"192.0.2.{(i % 250) + 1}" for i in range(n)]
    return raw.to_csv(index=False).encode("utf-8")


# ═════════════════════════════════════════════════════════════
# 6. LANDING PAGE  (choose who you are)
# ═════════════════════════════════════════════════════════════
def landing_page():
    st.title("🛡️ Robust NIDS Dashboard")
    st.caption("IoT network intrusion detection with explained, confidence-tiered response · CB014630")
    st.write("### Who are you?")
    st.write("Choose a role to continue. Each role sees a different page.")
    cards = [
        ("Admin", "🧑‍💼", "Receives alert messages and can see every log. Does not run scans."),
        ("Developer", "🧑‍💻", "Runs scans on the CICIoT2023 test data and the response checks. Sees only your own logs."),
        ("User", "👤", "Uploads your own file and scans it. Anything suspicious is sent to the Admin as an alert. Sees only your own logs."),
    ]
    cols = st.columns(3)
    for col, (r, icon, desc) in zip(cols, cards):
        with col:
            with st.container(border=True):
                st.markdown(f"### {icon} {r}")
                st.write(desc)
                if st.button(f"Continue as {r}", key=f"btn_{r}", width="stretch"):
                    st.session_state.pending_role = r
                    st.rerun()

    pending = st.session_state.get("pending_role")
    if pending:
        st.divider()
        st.subheader(f"Continue as {pending}")
        need_pass = bool(PASSCODES.get(pending))
        name = ""
        if pending != "Admin":
            name = st.text_input("Your name", key="name_input", max_chars=40)
        code = st.text_input("Passcode", type="password", key="pass_input") if need_pass else ""
        c1, c2, _ = st.columns([1, 1, 4])
        if c1.button("Enter", type="primary"):
            nm = (name or "").strip()
            if pending != "Admin" and not nm:
                st.error("Please type your name first.")
            elif need_pass and code != PASSCODES[pending]:
                st.error("Wrong passcode.")
            else:
                st.session_state.role = pending
                st.session_state.name = nm or "admin"
                st.session_state.pending_role = None
                st.rerun()
        if c2.button("Back"):
            st.session_state.pending_role = None
            st.rerun()


def sidebar(role, owner):
    with st.sidebar:
        st.header(f"{role}")
        st.write(f"Signed in as **{owner}**")
        if st.button("↩ Switch role / sign out"):
            for k in ("role", "name", "pending_role", "user_scan", "dev_demo", "sample_csv"):
                st.session_state.pop(k, None)
            st.rerun()
        st.divider()
        st.write(f"HIGH ≥ {HIGH_THRESHOLD:.0%} · MEDIUM ≥ {MEDIUM_THRESHOLD:.0%}")


# ═════════════════════════════════════════════════════════════
# 7. SHARED: MY LOGS (Developer and User)
# ═════════════════════════════════════════════════════════════
def count_heatmap(table, row_title):
    """Simple, always-readable heatmap drawn as a coloured HTML table.
    table: rows x attack types, each cell = number of attacks."""
    top = max(int(table.values.max()), 1)
    shades = ["#fee0d2", "#fcbba1", "#fc9272", "#fb6a4a", "#de2d26", "#a50f15"]

    def cell_style(v):
        if v == 0:
            return "background:#f2f2f2;color:#999999;"
        k = min(len(shades) - 1, int((v / top) * (len(shades) - 1) + 0.5))
        text = "#ffffff" if k >= 3 else "#222222"
        return f"background:{shades[k]};color:{text};"

    th = "padding:10px 14px;background:#333333;color:#ffffff;font-weight:600;text-align:center;"
    html = ['<table style="border-collapse:collapse;width:100%;font-size:15px;">',
            f'<tr><th style="{th}text-align:left;">{row_title}</th>']
    html += [f'<th style="{th}">{c}</th>' for c in table.columns]
    html.append("</tr>")
    for name, row in table.iterrows():
        html.append(f'<tr><td style="padding:10px 14px;background:#ffffff;color:#222222;'
                    f'font-weight:600;border:2px solid #ffffff;">{name}</td>')
        for v in row.values:
            html.append(f'<td style="{cell_style(int(v))}text-align:center;font-size:20px;'
                        f'font-weight:700;padding:10px;border:2px solid #ffffff;">{int(v)}</td>')
        html.append("</tr>")
    html.append("</table>")
    st.markdown("".join(html), unsafe_allow_html=True)


def user_heatmap(mine, last=10):
    """User's own heatmap: one row per uploaded file (scan), one column per attack type."""
    att = mine[~mine["attack"].isin(["Benign", "-"])]
    if att.empty:
        st.info("No attacks found in your scans yet, so there is nothing to show in the heatmap.")
        return
    first = att.groupby("scan_id")["time"].min()
    keep = first.sort_values(ascending=False).head(last).index        # newest scans only
    att = att[att["scan_id"].isin(keep)]
    att = att.assign(File=att["source"] + "  (" + att["scan_id"].map(first).str[:16] + ")")
    order = att.groupby("File")["time"].min().sort_values(ascending=False).index
    table = pd.crosstab(att["File"], att["attack"]).loc[order]         # newest first, 0 where none
    count_heatmap(table, "File scanned")
    st.caption(f"Each row is one file you scanned (newest {last} shown). Each number is how many attacks "
               "of that type were found in the file. Darker red = more attacks; grey = none.")


def my_logs_tab(role, owner):
    st.subheader("My logs")
    st.caption("Only scans run by you (same name and role) are shown here.")
    ev = visible_to(load_events(), role)
    mine = ev[(ev["owner"] == owner) & (ev["role"] == role)]
    if st.button("🔄 Refresh", key=f"refresh_{role}"):
        st.rerun()
    if mine.empty:
        st.info("No logs yet. Run a scan first.")
        msg = st.session_state.pop(f"delmsg_{role}", None)
        if msg:
            st.success(msg)
        return
    c1, c2, c3 = st.columns(3)
    c1.metric("Logged flows", f"{len(mine):,}")
    c2.metric("Attacks", f"{(~mine['attack'].isin(['Benign', '-'])).sum():,}")
    if role == "Developer":
        c3.metric("HIGH-tier flows", f"{(mine['tier'] == 'HIGH').sum():,}")
        cols = ["time", "source", "flow", "attack", "confidence", "tier", "action", "why"]
    else:
        c3.metric("Sent to Admin", f"{int(mine['alert'].sum()):,}")
        mine = mine.copy()
        mine["sent_to_admin"] = np.where(mine["alert"], "Yes", "No")
        cols = ["time", "source", "flow", "attack", "confidence", "tier", "action", "sent_to_admin"]
        st.write("**My attack heatmap** — what was found in each file you scanned")
        user_heatmap(mine)
        st.write("**My logged flows**")
    only_attacks = st.checkbox("Attacks only", value=True, key=f"att_{role}")
    view = mine[~mine["attack"].isin(["Benign"])] if only_attacks else mine
    view = view.sort_values("time", ascending=False)
    # pretty() needs the original columns, so index by the same rows
    disp = pretty(view, cols)
    st.dataframe(disp.head(1000), width="stretch")
    st.download_button("⬇️ Download my logs", disp.to_csv(index=False).encode("utf-8"),
                       "my_logs.csv", "text/csv", key=f"dl_{role}")
    delete_logs_box(role, owner)


# ═════════════════════════════════════════════════════════════
# 8. DEVELOPER PAGE
# ═════════════════════════════════════════════════════════════
def show_flow_result(owner, flow_label, attack, conf, reasons, true_label=None):
    ev, tier, action, icon, cmds = make_event(owner, "Developer", "Check a Flow", new_scan_id(),
                                              flow_label, attack, conf, reason_short(reasons))
    save_events([ev])
    c1, c2, c3 = st.columns(3)
    c1.metric("Verdict", attack)
    c2.metric("Confidence", f"{conf*100:.1f}%")
    c3.metric("Tier", f"{icon} {tier}")
    st.markdown("#### 1. What did the system find?")
    if attack == "Benign":
        st.success(f"It thinks this traffic is **normal and harmless**. It is **{conf*100:.0f}% sure**.")
    else:
        st.info(f"It thinks this is a **{attack}** attack. It is **{conf*100:.0f}% sure**.  \n"
                f"*{attack} means: {ATTACK_INFO.get(attack, '')}*")
    st.markdown("#### 2. What did it decide to do?")
    st.warning(f"**{action}**  \n{ACTION_PLAIN.get(action, '')}  \n\n"
               f"*Why this level ({icon} {tier}): {NEXT_STEP[tier]}*")
    if attack != "Benign":
        st.markdown("#### 3. What made it think so?")
        st.markdown(make_reasons(reasons))
        st.caption("These clues are the traits of the traffic that mattered most to the decision.")


def developer_page(owner):
    global y_test
    _, _, y_test = load_testdata()
    class_index = build_class_index()

    st.title("🧑‍💻 Developer")
    tabs = st.tabs(["🔍 Check a Flow", "🎬 Auto Demo", "🧪 Response Self-Test", "🔥 SHAP Heatmap", "📋 My Logs"])

    with tabs[0]:
        st.subheader("Check one network flow")
        st.write("Pick a type of traffic, then use the slider to choose one real recorded flow of that type.")
        atk = st.selectbox("Type of traffic", CLASSES)
        pool = class_index[atk]
        pick = st.slider("Which one of the first 500 flows of this type?", 0, max(len(pool) - 1, 0), 0)
        row = int(pool[pick]) if len(pool) else None
        if row is not None and st.button("Analyse this flow", type="primary"):
            x = test_features([row])[0]
            cls, conf, _ = predict_batch(x.reshape(1, -1))
            attack = CLASSES[int(cls[0])]
            reasons = top_reasons(x, int(cls[0])) if attack != "Benign" else []
            show_flow_result(owner, f"test#{row}", attack, float(conf[0]), reasons,
                             true_label=CLASSES[int(y_test[row])])

    with tabs[1]:
        st.subheader("Auto demo — a mixed stream of traffic")
        n_demo = st.slider("Number of flows", 10, 60, 20)
        if st.button("Run demo", type="primary"):
            rng = np.random.RandomState(int(datetime.now().timestamp()) % 10000)
            per = max(n_demo // len(CLASSES), 1)
            picks = []
            for name in CLASSES:
                pool = class_index[name]
                if len(pool):
                    picks += list(rng.choice(pool, min(per, len(pool)), replace=False))
            rng.shuffle(picks)
            picks = picks[:n_demo]
            Xb = test_features(picks)
            cls, conf, _ = predict_batch(Xb)
            sid, events, rows, correct = new_scan_id(), [], [], []
            for j, r in enumerate(picks):
                attack = CLASSES[int(cls[j])]
                reasons = top_reasons(Xb[j], int(cls[j])) if attack != "Benign" else []
                ev, tier, action, icon, _ = make_event(owner, "Developer", "Auto Demo", sid, f"test#{r}",
                                                       attack, float(conf[j]), reason_short(reasons))
                events.append(ev)
                correct.append(attack == CLASSES[int(y_test[r])])   # used only for the accuracy number
                rows.append({"Flow": f"test#{r}", "Predicted": attack,
                             "Confidence": f"{conf[j]*100:.1f}%", "Tier": f"{icon} {tier}", "Action": action})
            save_events(events)
            res = pd.DataFrame(rows)
            st.session_state["dev_demo"] = {"res": res, "acc": float(np.mean(correct))}
        d = st.session_state.get("dev_demo")
        if d:
            st.metric("Accuracy on this demo", f"{d['acc']*100:.0f}%")
            st.dataframe(d["res"], width="stretch")
            st.caption("Saved to My Logs.")

    with tabs[2]:
        st.subheader("Response self-test")
        st.write("Checks the response rules for every attack type at several confidence levels, including the "
                 "boundaries (0.85 / 0.8499 and 0.60 / 0.5999).")
        if st.button("Run self-test", type="primary"):
            rows = []
            for atk in ["DDoS", "DoS", "BruteForce", "Reconnaissance"]:
                for c in [0.99, 0.85, 0.8499, 0.70, 0.60, 0.5999, 0.30]:
                    tier, action, _ = decide_response(atk, c)
                    if c >= 0.85:
                        exp_t, exp_a = "HIGH", HIGH_ACTIONS[atk]
                    elif c >= 0.60:
                        exp_t, exp_a = "MEDIUM", "ALERT ADMIN + LOG FOR REVIEW"
                    else:
                        exp_t, exp_a = "LOW", "FLAG ONLY — NO ACTION"
                    ok = (tier == exp_t and action == exp_a)
                    rows.append({"Attack": atk, "Confidence": c, "Tier": tier, "Action": action,
                                 "Result": "PASS" if ok else "FAIL"})
            for c in [0.99, 0.5]:
                tier, action, _ = decide_response("Benign", c)
                rows.append({"Attack": "Benign", "Confidence": c, "Tier": tier, "Action": action,
                             "Result": "PASS" if (tier == "BENIGN" and action == "No action required") else "FAIL"})
            t = pd.DataFrame(rows)
            passed = int((t["Result"] == "PASS").sum())
            (st.success if passed == len(t) else st.error)(f"{passed} / {len(t)} checks passed")
            st.dataframe(t, width="stretch")
            ev = {"id": uuid.uuid4().hex[:10], "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                  "owner": owner, "role": "Developer", "source": "Response Self-Test", "scan_id": new_scan_id(),
                  "flow": "self-test", "attack": "-", "confidence": 0.0, "tier": "-",
                  "action": f"{passed}/{len(t)} checks passed", "why": "", "src_ip": "", "commands": "",
                  "mode": "", "alert": False, "status": ""}
            save_events([ev])

    with tabs[3]:
        st.subheader("SHAP heatmap — which features matter for each class")
        shap_heatmap_section("dev")

    with tabs[4]:
        my_logs_tab("Developer", owner)


# ═════════════════════════════════════════════════════════════
# 9. USER PAGE
# ═════════════════════════════════════════════════════════════
def user_page(owner):
    st.title("👤 User")
    st.info("Upload your own flow file and scan it. Anything suspicious is sent to the administrator as an alert. "
            "You don't need to do anything else.")
    tabs = st.tabs(["📁 Scan Your Data", "📋 My Logs", "❓ Help"])

    with tabs[0]:
        st.subheader("Upload your flow data (CSV)")
        st.write(f"The file needs the {len(BASE_FEATURES)} feature columns listed below (same names as CICIoT2023). "
                 "Optional: a `label` column (to check accuracy) and a `src_ip` column.")
        with st.expander("Required columns"):
            st.code(", ".join(BASE_FEATURES))
        if st.button("Prepare a sample file to try"):
            st.session_state["sample_csv"] = make_sample_csv()
        if st.session_state.get("sample_csv"):
            st.download_button("⬇️ Download sample CSV (50 flows)", st.session_state["sample_csv"],
                               "sample_flows.csv", "text/csv")
        up = st.file_uploader("Upload CSV", type=["csv"])
        do_shap = st.checkbox("Explain the first 25 attacks (slower)", value=True)
        if up is not None and st.button("Scan this file", type="primary"):
            try:
                df = pd.read_csv(up, nrows=MAX_UPLOAD_ROWS)
            except Exception as e:
                st.error(f"Could not read the file: {e}")
                df = None
            if df is not None:
                X, out_share, err = prepare_uploaded(df)
                if err:
                    st.error(err)
                else:
                    cls, conf, _ = predict_batch(X)
                    ip_col = find_ip_column(df)
                    proto_cols = [c for c in ("TCP", "UDP", "ICMP") if c in df.columns]
                    sid, events, rows, shap_done, logged = new_scan_id(), [], [], 0, 0
                    for i in range(len(df)):
                        attack = CLASSES[int(cls[i])]
                        tier, action, icon = decide_response(attack, float(conf[i]))
                        reasons = []
                        if attack != "Benign" and (do_shap and shap_done < 25):
                            reasons = top_reasons(X[i], int(cls[i]))
                            shap_done += 1
                        sent = tier in ("HIGH", "MEDIUM")
                        if attack != "Benign" and logged < MAX_LOGGED_PER_SCAN:
                            src = clean_ip(df[ip_col].iloc[i]) if ip_col else None
                            proto = "tcp"
                            for c in proto_cols:
                                try:
                                    if float(df[c].iloc[i]) == 1:
                                        proto = c.lower()
                                        break
                                except Exception:
                                    pass
                            ev, *_ = make_event(owner, "User", f"Upload: {up.name}", sid, f"row#{i}", attack,
                                                float(conf[i]), reason_short(reasons), src, proto)
                            events.append(ev)
                            logged += 1
                        rows.append({"Row": i, "Predicted": attack, "Confidence": f"{conf[i]*100:.1f}%",
                                     "Tier": f"{icon} {tier}",
                                     "Response (stated only)": action,
                                     "Admin alert": "Sent" if sent else "-"})
                    save_events(events)
                    res = pd.DataFrame(rows)
                    acc = None
                    if "label" in df.columns:
                        acc = float((df["label"].astype(str).values == res["Predicted"].values).mean())
                    n_alert = int(sum(1 for e in events if e["alert"]))
                    st.session_state["user_scan"] = {
                        "res": res, "sid": sid, "n_alert": n_alert, "acc": acc, "out_share": out_share,
                        "capped": int((res["Predicted"] != "Benign").sum()) > MAX_LOGGED_PER_SCAN,
                    }
        s = st.session_state.get("user_scan")
        if s:
            res = s["res"]
            if s["out_share"] > 0.2:
                st.warning(f"{s['out_share']:.0%} of rows had values outside the range the model was trained on. "
                           "Results may be less reliable.")
            m1, m2, m3 = st.columns(3)
            m1.metric("Flows scanned", f"{len(res):,}")
            m2.metric("Suspicious flows", f"{(res['Predicted'] != 'Benign').sum():,}")
            m3.metric("Alerts sent to admin", f"{s['n_alert']:,}")
            if s["n_alert"] > 0:
                st.warning(f"🔔 {s['n_alert']} suspicious flows were reported to the administrator (scan {s['sid']}).")
            else:
                st.success("Nothing serious found. No alert was sent.")
            if s["capped"]:
                st.caption(f"Only the first {MAX_LOGGED_PER_SCAN:,} suspicious flows were logged.")
            if s["acc"] is not None:
                st.success(f"Accuracy against your `label` column: {s['acc']*100:.2f}%")
            st.bar_chart(res["Predicted"].value_counts())
            st.dataframe(res.head(1000), width="stretch")
            st.caption("The response is stated only: it shows what the system would do, for example "
                       "\"BLOCK PORT + REDIRECT TO HONEYPOT\". Nothing is carried out on your network. "
                       "Fairly or very sure detections are also sent to the administrator as an alert.")
            st.download_button("⬇️ Download results", res.to_csv(index=False).encode("utf-8"),
                               "nids_results.csv", "text/csv")

    with tabs[1]:
        my_logs_tab("User", owner)

    with tabs[2]:
        st.markdown("""
**User page.** Upload your own flow file and scan it.

- The system checks every flow and decides if it is normal or an attack.
- If it finds something suspicious (fairly or very sure), it **sends an alert to the administrator**. You don't take any action yourself.
- **My Logs** shows your own scans only, with a heatmap of the attacks found in each file you scanned.

**What does "sent to administrator" mean?** The administrator sees your alert in their inbox and decides what to do.
""")
        for k, v in ATTACK_INFO.items():
            st.write(f"**{k}**: {v}")


# ═════════════════════════════════════════════════════════════
# 10. ADMIN PAGE
# ═════════════════════════════════════════════════════════════
def admin_page():
    st.title("🧑‍💼 Administrator")
    ev = visible_to(load_events(), "Admin")
    new_alerts = ev[ev["alert"] & (ev["status"] == "NEW")]
    n_msgs = new_alerts["scan_id"].nunique() if not new_alerts.empty else 0
    tabs = st.tabs([f"📨 Alert Inbox ({n_msgs})", "📋 All Logs", "🛠️ Dry-run Actions", "📊 Overview", "❓ Help"])

    with tabs[0]:
        st.subheader("Alert messages")
        c1, c2 = st.columns([1, 4])
        if c1.button("🔄 Refresh"):
            st.rerun()
        show_read = c2.checkbox("Also show messages already marked as read", value=False)
        al = ev[ev["alert"]]
        if al.empty:
            st.info("No alerts yet. They appear here when a User scans a file and something suspicious is found.")
        else:
            groups = []
            for sid, g in al.groupby("scan_id", sort=False):
                unread = bool((g["status"] == "NEW").any())
                groups.append((g["time"].min(), sid, g, unread))
            groups.sort(key=lambda t: t[0], reverse=True)
            shown = 0
            for t, sid, g, unread in groups:
                if not unread and not show_read:
                    continue
                shown += 1
                n_high = int((g["tier"] == "HIGH").sum())
                n_med = int((g["tier"] == "MEDIUM").sum())
                top = ", ".join(f"{k} ({v})" for k, v in g["attack"].value_counts().head(3).items())
                with st.container(border=True):
                    st.markdown(f"{'🔴 **NEW**' if unread else '✅ read'} · **{g['owner'].iloc[0]}** · "
                                f"{g['source'].iloc[0]} · {t}")
                    st.write(f"{len(g)} suspicious flows: **{n_high} HIGH**, **{n_med} MEDIUM**. Most common: {top}.")
                    st.caption(f"Scan id: {sid}")
                    with st.expander("See the flows"):
                        st.dataframe(pretty(g.head(200), ["flow", "attack", "confidence", "tier", "action", "why", "src_ip"]),
                                     width="stretch")
                    if unread and st.button("Mark as read", key=f"ack_{sid}"):
                        full = load_events()
                        mask = full["alert"] & (full["scan_id"] == sid)
                        full.loc[mask, "status"] = "ACKNOWLEDGED"
                        rewrite_events(full)
                        st.rerun()
            if shown == 0:
                st.success("No unread alerts. 🎉")

    with tabs[1]:
        st.subheader("All logs (every role)")
        if ev.empty:
            st.info("No logs yet.")
            msg = st.session_state.pop("delmsg_Admin", None)
            if msg:
                st.success(msg)
        else:
            f1, f2, f3 = st.columns(3)
            roles = f1.multiselect("Role", ["Developer", "User"], default=["Developer", "User"])
            owners = ["All"] + sorted(ev["owner"].unique().tolist())
            owner = f2.selectbox("Person", owners)
            tiers = f3.multiselect("Tier", ["HIGH", "MEDIUM", "LOW", "BENIGN", "-"],
                                   default=["HIGH", "MEDIUM", "LOW", "BENIGN", "-"])
            only_att = st.checkbox("Attacks only", value=True)
            v = ev[ev["role"].isin(roles) & ev["tier"].isin(tiers)]
            if owner != "All":
                v = v[v["owner"] == owner]
            if only_att:
                v = v[~v["attack"].isin(["Benign", "-"])]
            v = v.sort_values("time", ascending=False)
            cols = ["time", "owner", "role", "source", "flow", "attack", "confidence", "tier", "action", "src_ip"]
            disp = pretty(v, cols)
            st.write(f"{len(v):,} rows")
            st.dataframe(disp.head(2000), width="stretch")
            st.download_button("⬇️ Download these logs", disp.to_csv(index=False).encode("utf-8"),
                               "all_logs.csv", "text/csv")
            delete_logs_box("Admin")

    with tabs[2]:
        st.subheader("Dry-run actions (from developer scans)")
        d = ev[ev["commands"] != ""].sort_values("time", ascending=False)
        if d.empty:
            st.info("No dry-run commands logged yet.")
        else:
            disp = d[["time", "owner", "flow", "attack", "tier", "action", "commands", "mode"]]
            st.dataframe(disp.head(1000), width="stretch")
            st.download_button("⬇️ Download dry-run log", disp.to_csv(index=False).encode("utf-8"),
                               "dry_run_actions.csv", "text/csv")
            st.caption(f"Also written to: {ENFORCE_LOG}")

    with tabs[3]:
        st.subheader("Overview")
        att = ev[~ev["attack"].isin(["Benign", "-"])]
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Logged flows", f"{len(ev):,}")
        m2.metric("Attacks", f"{len(att):,}")
        m3.metric("Unread alert messages", f"{n_msgs:,}")
        m4.metric("Dry-run commands", f"{(ev['commands'] != '').sum():,}")
        if not att.empty:
            a, b = st.columns(2)
            a.write("Attacks by type")
            a.bar_chart(att["attack"].value_counts())
            b.write("Attacks by tier")
            b.bar_chart(att["tier"].value_counts())
            st.write("**Attack heatmap** — who found which attacks")
            attack_heatmap(att)
        st.divider()
        st.write("**Model SHAP heatmap** — which features the detection model relies on for each class")
        st.caption("This one is not from anyone's scan. It describes the model itself, measured on "
                   "CICIoT2023 test data, so it is the same for every user.")
        shap_heatmap_section("admin")
        st.divider()
        with st.expander("Danger zone: delete all logs"):
            sure = st.checkbox("I understand this deletes every log and alert for everyone.")
            if st.button("Delete all logs", disabled=not sure):
                for p in (EVENTS_FILE, ENFORCE_LOG):
                    try:
                        os.remove(p)
                    except Exception:
                        pass
                st.rerun()

    with tabs[4]:
        st.markdown("""
**Administrator page.**

- **Alert Inbox:** when a User scans a file and the system is fairly or very sure something is an attack, a message arrives here (one message per scan). Open it to see the flows, then mark it as read.
- **All Logs:** every scan by every Developer and User. Filter by role, person or tier.
- **Dry-run Actions:** the firewall commands that developer scans built. They were logged only, never run.
- **Overview:** totals, charts, the attack heatmap (how many attacks of each type were found in each person's scans) and the model SHAP heatmap (which features the model relies on for each class; the same for everyone).
- **Deleting logs:** "Delete old logs" (in All Logs) removes logs from the Admin pages only. When a User or Developer deletes their own logs, the Admin still sees them.

**What should I do with an alert?** The alert shows the attack type and the action the system recommends. Acting on it (for example blocking a device) is up to you, outside this dashboard.
""")


# ═════════════════════════════════════════════════════════════
# 11. ROUTER
# ═════════════════════════════════════════════════════════════
role = st.session_state.get("role")
if role not in ("Admin", "Developer", "User"):
    landing_page()
    st.stop()

owner = st.session_state.get("name", "unknown")
sidebar(role, owner)

try:
    ensemble, meta, explainer = load_core()
except Exception as e:
    st.error(f"Could not load the v3 files from {V3}. Run v3_step6_dashboard_files.py first. "
             f"Error: {e}")
    st.stop()
CLASSES = list(meta["class_names"])
all_features = meta["features"]["extended"]                 # 32 features
BASE_FEATURES = [f for f in all_features if f not in ENGINEERED]   # 29 raw columns
scaler = meta["scalers"]["extended"]

if role == "Admin":
    admin_page()
else:
    if role == "Developer":
        try:
            developer_page(owner)
        except FileNotFoundError as e:
            st.error(f"Could not load the CICIoT2023 test data: {e}")
    else:
        user_page(owner)
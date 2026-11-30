import json
import sqlite3
import requests
import streamlit as st
 
DB_FILE = "tickets.db"
TABLE_NAME = "tickets"
API_ENDPOINT = "https://your-api-endpoint.com"
API_KEY = "YOUR_API_KEY_HERE"
 
st.set_page_config(page_title="AI Support Ticket Analyzer")
 
def get_conn():
    conn = sqlite3.connect(DB_FILE)
    conn.row_factory = sqlite3.Row
    return conn
 
def init_extra_cols():
    conn = get_conn()
    cols = [r["name"] for r in conn.execute(f"PRAGMA table_info({TABLE_NAME})")]
    for col in ["description", "user_impact", "error_message", "ai_json"]:
        if col not in cols:
            conn.execute(f"ALTER TABLE {TABLE_NAME} ADD COLUMN {col} TEXT")
    conn.commit()
    conn.close()
 
def analyze_with_api(payload_text):
    headers = {"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"}
    body = {
        "model": "gpt-4o-mini",
        "messages": [
            {"role": "system", "content": "Return ONLY valid JSON with keys: category, priority, confidence, summary, causes (list of {cause, likelihood}), actions (list of strings)."},
            {"role": "user", "content": payload_text}
        ]
    }
    res = requests.post(API_ENDPOINT, headers=headers, json=body, timeout=30)
    res.raise_for_status()
    text = res.json()["choices"][0]["message"]["content"].strip().strip("`").removeprefix("json").strip()
    return json.loads(text)
 
init_extra_cols()
 
if st.button("← Back"):
    st.switch_page("app.py")
 
ticket_id = st.session_state.get("selected_ticket_id")
if not ticket_id:
    st.warning("No ticket selected.")
    st.stop()
 
conn = get_conn()
row = conn.execute(f"SELECT * FROM {TABLE_NAME} WHERE ticket_id = ?", (ticket_id,)).fetchone()
conn.close()
 
if not row:
    st.error("Ticket not found.")
    st.stop()
 
ticket = dict(row)
if st.session_state.get("current_id") != ticket_id:
    st.session_state["current_id"] = ticket_id
    st.session_state["ai_data"] = json.loads(ticket["ai_json"]) if ticket.get("ai_json") else None
 
st.title(f"Ticket Analyzer — {ticket_id}")
 
# --- 1. TICKET INFORMATION ---
st.subheader("1. Ticket Information")
issue = st.text_input("Issue title *", value=ticket.get("issue") or "")
desc = st.text_area("Issue description *", value=ticket.get("description") or "")
 
c1, c2 = st.columns(2)
cats = ["Network / VPN", "Access / Identity", "Email", "Device / Hardware", "Application"]
urgs = ["Critical", "High", "Medium", "Low"]
imps = ["Individual user", "Multiple users", "Department / Team", "Organization-wide"]
 
cat = c1.selectbox("Service / Category", cats, index=cats.index(ticket["category"]) if ticket.get("category") in cats else 0)
urg = c1.selectbox("Urgency", urgs, index=urgs.index(ticket["urgency"]) if ticket.get("urgency") in urgs else 1)
imp = c2.selectbox("User Impact", imps, index=imps.index(ticket["user_impact"]) if ticket.get("user_impact") in imps else 0)
err = c2.text_input("Error message / code", value=ticket.get("error_message") or "")
 
b1, b2 = st.columns(2)
if b1.button("Analyze Ticket", type="primary"):
    with st.spinner("Analyzing..."):
        try:
            prompt = f"Title: {issue}\nDesc: {desc}\nCategory: {cat}\nUrgency: {urg}\nImpact: {imp}\nError: {err}"
            st.session_state["ai_data"] = analyze_with_api(prompt)
        except Exception as e:
            st.error(f"API Error: {e}")
 
if b2.button("Reset Analysis"):
    st.session_state["ai_data"] = None
    st.rerun()
 
# --- 2. AI ANALYSIS ---
ai = st.session_state.get("ai_data")
if ai:
    st.divider()
    st.subheader("2. AI Analysis")
    
    m1, m2, m3 = st.columns(3)
    m1.metric("Category", ai.get("category", cat))
    m2.metric("Priority", ai.get("priority", f"P2 - {urg}"))
    m3.metric("AI Confidence", ai.get("confidence", "86%"))
 
    st.write("**Ticket Summary**")
    st.write(ai.get("summary", ""))
 
    st.write("**Probable Root Causes**")
    for i, c in enumerate(ai.get("causes", []), 1):
        st.write(f"{i}. {c.get('cause')} — *{c.get('likelihood')}*")
 
    st.write("**Recommended Actions**")
    for act in ai.get("actions", []):
        st.write(f"✓ {act}")
 
    if st.button("Save Ticket & AI Analysis", type="primary"):
        conn = get_conn()
        conn.execute(f"""
            UPDATE {TABLE_NAME}
            SET issue=?, description=?, category=?, user_impact=?, urgency=?, error_message=?, ai_json=?, status='In Progress'
            WHERE ticket_id=?
        """, (issue, desc, cat, imp, urg, err, json.dumps(ai), ticket_id))
        conn.commit()
        conn.close()
        st.success(f"Saved successfully • Ticket ID {ticket_id}")
 

import json
import requests
import streamlit as st
 
st.set_page_config(page_title="AI Support Ticket Analyzer")
 
# --- API CONFIG (Matching your working setup) ---
deploymentName = "gpt-4.1"
apiVersion = "2024-12-01-preview"
CHAT_MODEL_API = f"https://aicafe.hcl.com/AICafeService/api/v1/subscription/openai/deployments/{deploymentName}/chat/completions?api-version={apiVersion}"
 
HEADERS = {
    "Content-Type": "application/json",
    "api-key": st.secrets["API_KEY"]
}
 
def analyze_with_api(payload_text):
    prompt = f"""
Analyze this IT support ticket and return ONLY valid JSON with these exact keys:
- "category": string
- "priority": string (e.g., "P1 - Critical", "P2 - High", "P3 - Medium", "P4 - Low")
- "confidence": string (e.g., "86%")
- "summary": 2-sentence concise technical summary
- "causes": list of 3 objects with {{"cause": string, "likelihood": "High" | "Medium" | "Low"}}
- "actions": list of 4 actionable troubleshooting steps (strings)
 
Ticket Details:
{payload_text}
"""
    payload = {
        "model": "gpt-4.1",
        "messages": [{"role": "user", "content": prompt}],
        "maxTokens": 500,
        "temperature": 0.2
    }
    res = requests.post(CHAT_MODEL_API, headers=HEADERS, json=payload, timeout=30)
    if res.status_code != 200:
        raise RuntimeError(f"API Error {res.status_code}: {res.text}")
        
    text = res.json()["choices"][0]["message"]["content"].strip()
    text = text.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    return json.loads(text)
 
# --- NAVIGATION & TICKET DATA ---
if st.button("← Back"):
    st.switch_page("app.py")
 
ticket = st.session_state.get("selected_ticket")
if not ticket:
    st.warning("No ticket selected. Please go back and click 'Open & Analyze' on a ticket.")
    st.stop()
 
ticket_id = ticket.get("ticket_id", "Unknown")
 
if st.session_state.get("current_id") != ticket_id:
    st.session_state["current_id"] = ticket_id
    st.session_state["ai_data"] = None
 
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
    with st.spinner("Analyzing ticket..."):
        try:
            details = f"Title: {issue}\nDescription: {desc}\nCategory: {cat}\nUrgency: {urg}\nUser Impact: {imp}\nError: {err}"
            st.session_state["ai_data"] = analyze_with_api(details)
        except Exception as e:
            st.error(str(e))
 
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
        st.session_state["selected_ticket"].update({
            "issue": issue,
            "description": desc,
            "category": cat,
            "user_impact": imp,
            "urgency": urg,
            "error_message": err
        })
        st.success(f"Saved successfully • Ticket ID {ticket_id}")
 

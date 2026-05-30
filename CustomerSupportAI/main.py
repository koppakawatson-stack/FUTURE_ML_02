import os
import sys
import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime

# Setup paths to import local modules
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "app"))

from app.ui_styles import get_custom_css
from app.predictor import TicketPredictor
from app.assets import RESUME_POINTS, LINKEDIN_POST, INTERVIEW_QAS

# Initialize Predictor
predictor = TicketPredictor(models_dir=os.path.join(os.path.dirname(os.path.abspath(__file__)), "models"))

# ----------------- PAGE CONFIG -----------------
st.set_page_config(
    page_title="HelixAI - Support Ticket Triage Hub",
    page_icon="🎫",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Inject custom CSS
st.markdown(get_custom_css(), unsafe_allow_html=True)

# ----------------- SESSION STATE INIT -----------------
if "history" not in st.session_state:
    # Pre-populate with some sample tickets to make analytics look beautiful instantly
    initial_samples = [
        {"ticket_id": "TCK-10001", "ticket_text": "Our payment gateway is showing a 500 error for all international customers. This is costing us thousands in lost sales!", "category": "Payment Problem", "priority": "High", "timestamp": "2026-05-27 08:30:15", "auto_escalate": True, "escalation_reason": "AI predicted High Priority. & Contains critical security/financial terms: double charged.", "confidence": 0.94},
        {"ticket_id": "TCK-10002", "ticket_text": "I received my order ORD-7892 today but the glass jar was completely shattered inside the box. I need a replacement.", "category": "Delivery Issue", "priority": "Medium", "timestamp": "2026-05-27 09:12:44", "auto_escalate": False, "escalation_reason": "", "confidence": 0.88},
        {"ticket_id": "TCK-10003", "ticket_text": "I forgot my account password and when I click on the reset password link, I don't receive any email in my inbox.", "category": "Account Access", "priority": "Medium", "timestamp": "2026-05-27 10:05:00", "auto_escalate": False, "escalation_reason": "", "confidence": 0.91},
        {"ticket_id": "TCK-10004", "ticket_text": "Can I get a full refund for my Pro plan subscription? I cancelled it last week but was still charged this morning.", "category": "Refund Request", "priority": "High", "timestamp": "2026-05-27 10:45:22", "auto_escalate": True, "escalation_reason": "AI predicted High Priority.", "confidence": 0.89},
        {"ticket_id": "TCK-10005", "ticket_text": "How do I upgrade my subscription plan from Basic to Pro for our development team?", "category": "General Inquiry", "priority": "Low", "timestamp": "2026-05-27 11:15:30", "auto_escalate": False, "escalation_reason": "", "confidence": 0.96},
        {"ticket_id": "TCK-10006", "ticket_text": "CRITICAL OUTAGE: The entire server is unresponsive. Our API endpoints are returning timeouts.", "category": "Technical Issue", "priority": "High", "timestamp": "2026-05-27 11:28:10", "auto_escalate": True, "escalation_reason": "AI predicted High Priority. & Contains critical security/financial terms: server down.", "confidence": 0.97}
    ]
    st.session_state.history = pd.DataFrame(initial_samples)

if "active_page" not in st.session_state:
    st.session_state.active_page = "Dashboard Home"

# ----------------- PRESETS FOR PREDICTOR -----------------
PRESETS = {
    "Select a preset sample...": "",
    "🔥 Critical Outage (Technical Issue)": "Our production database server is down. We are getting a 'Connection timed out' error on the login screen. Nobody can access the system! Please help immediately.",
    "💳 Double Charged (Payment Problem)": "I noticed an unauthorized duplicate charge of $99.99 on my credit card statement for order TXN-839201. Please reverse this billing charge.",
    "📦 Damaged Shipment (Delivery Issue)": "My package with tracking ID USPS-984210984 was marked as delivered today, but when I opened the box, the product was completely cracked and broken.",
    "🔒 Lost 2FA Token (Account Access)": "I lost my 2FA authentication device and I am locked out of my corporate profile. I need my 2FA reset so I can log in.",
    "💰 Refund Query (Refund Request)": "I would like to request a refund under your 30-day money-back guarantee. The app features do not fit our company's workflow.",
    "ℹ️ Enterprise Info (General Inquiry)": "Do you offer custom pricing and volume discounts for educational organizations? I want to request an enterprise product brochure."
}

# ----------------- SIDEBAR -----------------
with st.sidebar:
    st.markdown("<h2 style='text-align: center; color: #a5b4fc;'>🌌 HelixAI</h2>", unsafe_allow_html=True)
    st.markdown("<p style='text-align: center; font-size: 14px; color: #64748b;'>Enterprise Support Triage Console</p>", unsafe_allow_html=True)
    st.markdown("---")
    
    # Navigation buttons
    pages = [
        ("🏠 Dashboard Home", "Dashboard Home"),
        ("🔍 Real-Time Predictor", "Real-Time Predictor"),
        ("📊 Helpdesk Analytics", "Helpdesk Analytics"),
        ("⚙️ AI Performance & Admin", "AI Performance & Admin"),
        ("📂 Ticket Archives", "Ticket Archives"),
        ("💡 Portfolio & Prep", "Portfolio & Prep")
    ]
    
    for label, target in pages:
        if st.button(label, key=f"nav_{target}"):
            st.session_state.active_page = target
            st.rerun()
            
    st.markdown("---")
    st.markdown("### 🟢 System Status")
    
    # Check if models are trained and loadable
    models_trained = False
    try:
        predictor.load_models()
        models_trained = True
        st.success("AI Core: OPERATIONAL")
    except Exception:
        st.warning("AI Core: UNTRAINED")
        
    st.markdown(f"**Date:** {datetime.now().strftime('%Y-%m-%d')}")
    st.markdown("**Version:** 1.0.0 (Production)")
    st.markdown("<span style='font-size:11px;color:#475569;'>Designed by Senior AI Developer</span>", unsafe_allow_html=True)

# ----------------- RENDER PAGE -----------------
active = st.session_state.active_page

# ----------------- 1. DASHBOARD HOME -----------------
if active == "Dashboard Home":
    st.markdown("""
    <div class="hero-banner">
        <div class="hero-title">HelixAI Support Triage Hub</div>
        <div class="hero-subtitle">Real-Time NLP Ticket Classification & Priority Prediction System</div>
    </div>
    """, unsafe_allow_html=True)
    
    # KPI Grid
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f"""
        <div class="kpi-card kpi-blue">
            <div class="kpi-label">Total Classified Tickets</div>
            <div class="kpi-value">{len(st.session_state.history)}</div>
        </div>
        """, unsafe_allow_html=True)
    with c2:
        high_prio_count = len(st.session_state.history[st.session_state.history['priority'] == "High"])
        st.markdown(f"""
        <div class="kpi-card kpi-orange">
            <div class="kpi-label">Active Escalations</div>
            <div class="kpi-value">{high_prio_count}</div>
        </div>
        """, unsafe_allow_html=True)
    with c3:
        avg_conf = st.session_state.history['confidence'].mean() * 100
        st.markdown(f"""
        <div class="kpi-card kpi-purple">
            <div class="kpi-label">Mean AI Confidence</div>
            <div class="kpi-value">{avg_conf:.1f}%</div>
        </div>
        """, unsafe_allow_html=True)
    with c4:
        st.markdown("""
        <div class="kpi-card kpi-green">
            <div class="kpi-label">Helpdesk SLA Status</div>
            <div class="kpi-value">99.8%</div>
        </div>
        """, unsafe_allow_html=True)
        
    st.markdown("### 🚀 Platform Overview")
    col_a, col_b = st.columns([2, 1])
    
    with col_a:
        st.markdown("""
        <div class="glass-card">
            <h3>🔬 NLP & AI Pipeline Architecture</h3>
            <p>Our intelligent triage agent automatically analyzes customer support tickets as they arrive. By understanding semantic content, it classifies the ticket category and priority, routeing issues instantly to the correct team and flagging critical incidents for immediate resolution.</p>
            <div style="background: rgba(15,23,42,0.4); padding: 20px; border-radius: 8px; border: 1px solid rgba(255,255,255,0.05); margin-top: 15px;">
                <p><strong>1. Raw Ingestion:</strong> Normalizes incoming ticket emails or dashboard inputs.</p>
                <p><strong>2. NLP Preprocessing:</strong> Lowercasing, regex filtering, NLTK tokenization, stopword deletion, and WordNet lemmatization.</p>
                <p><strong>3. Feature Embedding:</strong> TF-IDF extraction representing word uni-grams and bi-grams with custom weighting.</p>
                <p><strong>4. AI Prediction:</strong> Multi-class Logistic Regression & Random Forest classifiers evaluate <i>Category</i> & <i>Priority</i>.</p>
                <p><strong>5. Escalate & Trigger:</strong> Runs safety keyword checks and triggers simulated Slack or Email notifications for High-Priority events.</p>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
    with col_b:
        st.markdown("""
        <div class="glass-card" style="height: 100%;">
            <h3>⚙️ Platform Tech Stack</h3>
            <ul>
                <li><strong>Backend:</strong> Python, Scikit-learn, joblib</li>
                <li><strong>NLP Suite:</strong> NLTK (Tokenization, WordNet Lemmatization)</li>
                <li><strong>Data Science:</strong> Pandas, NumPy</li>
                <li><strong>Visualizations:</strong> Plotly Express, Seaborn</li>
                <li><strong>UI Engine:</strong> Streamlit, Custom HTML5/CSS3</li>
            </ul>
            <div style="text-align: center; margin-top: 30px;">
                <span style="font-size: 60px;">🤖</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

# ----------------- 2. REAL-TIME PREDICTOR -----------------
elif active == "Real-Time Predictor":
    st.markdown("## 🔍 Real-Time Ticket Analyzer")
    st.markdown("Input a support message below to run real-time classification and priority prediction through the AI core.")
    
    # Preset selection
    preset_choice = st.selectbox("💡 Load a sample ticket preset:", list(PRESETS.keys()))
    
    # Form for submission
    with st.form("prediction_form"):
        # If preset is chosen, populate the text area
        default_text = PRESETS[preset_choice] if preset_choice != "Select a preset sample..." else ""
        ticket_text_input = st.text_area("✍️ Customer Message / Ticket Text:", value=default_text, height=180, 
                                        placeholder="Type or paste the support ticket here...")
        
        submitted = st.form_submit_button("Analyze Ticket 🚀")
        
    if submitted:
        if not ticket_text_input.strip():
            st.error("Please enter a ticket text message before analyzing.")
        else:
            with st.spinner("Analyzing text & calculating predictions..."):
                try:
                    result = predictor.predict(ticket_text_input)
                    
                    if not result["success"]:
                        st.error(f"❌ Prediction Failed: {result['error']}")
                    else:
                        # Success
                        st.balloons()
                        
                        # Save to session history (append at top or bottom)
                        new_id = f"TCK-{10001 + len(st.session_state.history)}"
                        new_row = {
                            "ticket_id": new_id,
                            "ticket_text": ticket_text_input,
                            "category": result["category"],
                            "priority": result["priority"],
                            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                            "auto_escalate": result["auto_escalate"],
                            "escalation_reason": result["escalation_reason"],
                            "confidence": max(result["category_confidence"], result["priority_confidence"])
                        }
                        # Append row
                        st.session_state.history = pd.concat([
                            pd.DataFrame([new_row]), 
                            st.session_state.history
                        ]).reset_index(drop=True)
                        
                        # Layout results
                        c_left, c_right = st.columns([1, 1])
                        
                        with c_left:
                            st.markdown(f"""
                            <div class="glass-card">
                                <h3>🏷️ Predicted Category</h3>
                                <hr style="border: 0.5px solid rgba(255,255,255,0.05); margin: 10px 0;">
                                <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 15px;">
                                    <span class="cat-tag" style="font-size: 18px; padding: 6px 14px;">{result['category']}</span>
                                    <span style="font-size: 20px; font-weight: 700; color: #8b5cf6;">{result['category_confidence']*100:.1f}% Match</span>
                                </div>
                            </div>
                            """, unsafe_allow_html=True)
                            
                            # Probabilities bar chart
                            probs_df = pd.DataFrame({
                                "Category": list(result["category_probabilities"].keys()),
                                "Probability": list(result["category_probabilities"].values())
                            }).sort_values(by="Probability", ascending=True)
                            
                            fig_cat = px.bar(
                                probs_df, x="Probability", y="Category", orientation="h",
                                title="Category Probability Distribution",
                                color="Probability",
                                color_continuous_scale="Purples",
                                template="plotly_dark"
                            )
                            fig_cat.update_layout(showlegend=False, height=250, margin=dict(l=10, r=10, t=30, b=10))
                            st.plotly_chart(fig_cat, use_container_width=True)
                            
                        with c_right:
                            # Color-coded priorities
                            prio = result['priority']
                            prio_class = "badge-low" if prio == "Low" else "badge-medium" if prio == "Medium" else "badge-high"
                            
                            st.markdown(f"""
                            <div class="glass-card">
                                <h3>⚡ Predicted Priority</h3>
                                <hr style="border: 0.5px solid rgba(255,255,255,0.05); margin: 10px 0;">
                                <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 15px;">
                                    <span class="badge {prio_class}" style="font-size: 18px; padding: 6px 14px;">{prio}</span>
                                    <span style="font-size: 20px; font-weight: 700; color: #f97316;">{result['priority_confidence']*100:.1f}% Confidence</span>
                                </div>
                            </div>
                            """, unsafe_allow_html=True)
                            
                            # Priority probabilities
                            prio_probs = pd.DataFrame({
                                "Priority": list(result["priority_probabilities"].keys()),
                                "Probability": list(result["priority_probabilities"].values())
                            })
                            fig_prio = px.pie(
                                prio_probs, values="Probability", names="Priority",
                                title="Priority Score Breakdown",
                                color="Priority",
                                color_discrete_map={"High": "#ef4444", "Medium": "#f97316", "Low": "#10b981"},
                                template="plotly_dark",
                                hole=0.4
                            )
                            fig_prio.update_layout(height=250, margin=dict(l=10, r=10, t=30, b=10))
                            st.plotly_chart(fig_prio, use_container_width=True)
                            
                        # Show Escalation Banner
                        if result["auto_escalate"]:
                            st.markdown(f"""
                            <div class="escalation-box">
                                <span style="font-size: 32px;">🚨</span>
                                <div>
                                    <h4 style="margin: 0; color: #ef4444;">AI Escalation Warning Initiated</h4>
                                    <p style="margin: 5px 0 0 0; color: #fca5a5; font-size: 14px;">
                                        <strong>Reason:</strong> {result['escalation_reason']}<br>
                                        <i>Action: Simulated email alert and Slack message successfully dispatched to support manager.</i>
                                    </p>
                                </div>
                            </div>
                            """, unsafe_allow_html=True)
                            
                        # NLP Preprocessing breakdown
                        st.markdown(f"""
                        <div class="glass-card" style="margin-top: 20px;">
                            <h4>🧠 NLP Token Preprocessing Breakdown</h4>
                            <p style="color: #94a3b8; margin-bottom: 8px;"><strong>Input Text:</strong> "{ticket_text_input}"</p>
                            <p style="color: #a5b4fc; font-weight: 600; margin: 0;"><strong>Lemmatized Bag-of-Words:</strong> "{result['cleaned_text']}"</p>
                        </div>
                        """, unsafe_allow_html=True)
                
                except Exception as e:
                    st.error(f"Error loading models or predicting: {e}")
                    st.info("Check if models are trained. Go to 'AI Performance & Admin' page to train models.")

# ----------------- 3. HELPDESK ANALYTICS -----------------
elif active == "Helpdesk Analytics":
    st.markdown("## 📊 Ticket Analytics & Queue Insights")
    st.markdown("Explore distribution patterns, frequency trends, and triage statistics of all classified tickets.")
    
    if len(st.session_state.history) == 0:
        st.warning("No tickets available in history. Run some predictions first!")
    else:
        df_hist = st.session_state.history
        
        # Grid layout for charts
        col1, col2 = st.columns(2)
        
        with col1:
            # Category Share (Pie)
            cat_counts = df_hist['category'].value_counts().reset_index()
            cat_counts.columns = ['Category', 'Count']
            fig_pie = px.pie(
                cat_counts, values='Count', names='Category',
                title="Support Category Distribution",
                template="plotly_dark",
                color_discrete_sequence=px.colors.qualitative.Pastel
            )
            st.plotly_chart(fig_pie, use_container_width=True)
            
        with col2:
            # Priority Count (Bar)
            prio_counts = df_hist['priority'].value_counts().reset_index()
            prio_counts.columns = ['Priority', 'Count']
            fig_bar_prio = px.bar(
                prio_counts, x='Priority', y='Count',
                title="Active Priority Queues",
                template="plotly_dark",
                color='Priority',
                color_discrete_map={"High": "#ef4444", "Medium": "#f97316", "Low": "#10b981"}
            )
            st.plotly_chart(fig_bar_prio, use_container_width=True)
            
        # Third Chart: Category vs Priority Stacked Chart
        st.markdown("### 📈 Cross-Analysis Matrix")
        
        cross_tab = pd.crosstab(df_hist['category'], df_hist['priority']).reset_index()
        # Ensure all columns present
        for col in ["Low", "Medium", "High"]:
            if col not in cross_tab.columns:
                cross_tab[col] = 0
                
        cross_tab_melt = pd.melt(cross_tab, id_vars=['category'], value_vars=['Low', 'Medium', 'High'])
        cross_tab_melt.columns = ['Category', 'Priority', 'Count']
        
        fig_cross = px.bar(
            cross_tab_melt, x='Category', y='Count', color='Priority',
            title="Ticket Category Breakdown by Priority Level",
            template="plotly_dark",
            color_discrete_map={"High": "#ef4444", "Medium": "#f97316", "Low": "#10b981"},
            barmode="stack"
        )
        st.plotly_chart(fig_cross, use_container_width=True)
        
        # Ticket arrival timeline
        st.markdown("### 🕒 Real-Time Triage Stream History")
        df_hist['hour'] = pd.to_datetime(df_hist['timestamp']).dt.strftime('%H:%M')
        # Sort chronologically for timeline chart
        timeline_df = df_hist.sort_values(by="timestamp").copy()
        fig_line = px.line(
            timeline_df, x="timestamp", y="confidence",
            title="AI Classification Confidence Stream Timeline",
            markers=True,
            line_shape="linear",
            template="plotly_dark",
            labels={"timestamp": "Ticket Timestamp", "confidence": "AI Confidence Score"}
        )
        fig_line.update_traces(line_color="#8b5cf6", marker=dict(size=8, color="#ef4444"))
        st.plotly_chart(fig_line, use_container_width=True)

# ----------------- 4. AI PERFORMANCE & ADMIN -----------------
elif active == "AI Performance & Admin":
    st.markdown("## ⚙️ AI Core Performance & Administration Console")
    st.markdown("Evaluate model accuracy profiles, view confusion matrices, or execute model retraining jobs.")
    
    # Retrain button
    c_btn1, c_btn2 = st.columns([1, 4])
    with c_btn1:
        retrain_clicked = st.button("🔄 Retrain AI Core Models")
    with c_btn2:
        st.markdown("<p style='margin-top: 8px; color: #94a3b8; font-size: 14px;'>Runs NLTK text processing and fits Scikit-learn pipelines on tickets_dataset.csv.</p>", unsafe_allow_html=True)
        
    if retrain_clicked:
        with st.spinner("Executing model retraining pipeline..."):
            try:
                import subprocess
                # Run the train.py script
                train_script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "app", "train.py")
                res = subprocess.run([sys.executable, train_script], capture_output=True, text=True, check=True)
                st.success("🎉 AI Core Models trained and updated successfully!")
                predictor.is_loaded = False # Force reload
            except Exception as e:
                st.error(f"Retraining failed: {e}")
                
    # Load comparison results from pickle
    try:
        results_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "model_comparison_results.pkl")
        if os.path.exists(results_path):
            comp_results = joblib.load(results_path)
            
            st.markdown("### 🏆 Algorithm Accuracy Comparison")
            
            # Category Accuracies
            cat_lr = comp_results["cat_Logistic Regression"]["accuracy"]
            cat_nb = comp_results["cat_Naive Bayes"]["accuracy"]
            cat_rf = comp_results["cat_Random Forest"]["accuracy"]
            
            # Priority Accuracies
            prio_lr = comp_results["prio_Logistic Regression"]["accuracy"]
            prio_nb = comp_results["prio_Naive Bayes"]["accuracy"]
            prio_rf = comp_results["prio_Random Forest"]["accuracy"]
            
            comp_df = pd.DataFrame({
                "Algorithm": ["Logistic Regression", "Naive Bayes", "Random Forest"] * 2,
                "Accuracy": [cat_lr, cat_nb, cat_rf, prio_lr, prio_nb, prio_rf],
                "Target Task": ["Category Classification"] * 3 + ["Priority Prediction"] * 3
            })
            
            fig_comp = px.bar(
                comp_df, x="Accuracy", y="Algorithm", color="Target Task",
                barmode="group", orientation="h",
                title="Model Classification Accuracy Comparison (Test Set)",
                template="plotly_dark",
                color_discrete_sequence=["#8b5cf6", "#f97316"]
            )
            fig_comp.update_layout(xaxis=dict(tickformat=".1%"))
            st.plotly_chart(fig_comp, use_container_width=True)
            
            # Confusion Matrix Tabulation
            st.markdown("### 📊 Confusion Matrices")
            tc1, tc2 = st.columns(2)
            
            with tc1:
                st.markdown("#### Category Classification (Logistic Regression)")
                cat_labels = list(comp_results["cat_Logistic Regression"]["report"].keys())[:-3] # exclude accuracy, macro, weighted
                cm_cat = np.array(comp_results["cat_Logistic Regression"]["cm"])
                
                fig_cm_cat = px.imshow(
                    cm_cat, x=cat_labels, y=cat_labels,
                    text_auto=True, color_continuous_scale="Purples",
                    title="Confusion Matrix - Category",
                    template="plotly_dark"
                )
                fig_cm_cat.update_layout(height=400, margin=dict(l=10, r=10, t=40, b=10))
                st.plotly_chart(fig_cm_cat, use_container_width=True)
                
            with tc2:
                st.markdown("#### Priority Prediction (Logistic Regression)")
                prio_labels = ["High", "Low", "Medium"] # alphabet order
                cm_prio = np.array(comp_results["prio_Logistic Regression"]["cm"])
                
                fig_cm_prio = px.imshow(
                    cm_prio, x=prio_labels, y=prio_labels,
                    text_auto=True, color_continuous_scale="Oranges",
                    title="Confusion Matrix - Priority",
                    template="plotly_dark"
                )
                fig_cm_prio.update_layout(height=400, margin=dict(l=10, r=10, t=40, b=10))
                st.plotly_chart(fig_cm_prio, use_container_width=True)
                
        else:
            st.info("Performance stats are loading. Please retrain models to generate details.")
    except Exception as e:
        st.warning(f"Could not load detailed performance metrics: {e}")

# ----------------- 5. TICKET ARCHIVES -----------------
elif active == "Ticket Archives":
    st.markdown("## 📂 Ticket Archives Database")
    st.markdown("Search, filter, and audit all tickets processed by the HelixAI engine.")
    
    df_db = st.session_state.history.copy()
    
    # Filter Row
    fc1, fc2, fc3 = st.columns(3)
    with fc1:
        search_query = st.text_input("🔍 Search customer message content:", value="", placeholder="Type keyword (e.g., billing, server)...")
    with fc2:
        cat_filter = st.selectbox("🏷️ Filter by Category:", ["All Categories"] + list(df_db["category"].unique()))
    with fc3:
        prio_filter = st.selectbox("⚡ Filter by Priority:", ["All Priorities"] + list(df_db["priority"].unique()))
        
    # Apply filters
    if search_query:
        df_db = df_db[df_db["ticket_text"].str.contains(search_query, case=False)]
    if cat_filter != "All Categories":
        df_db = df_db[df_db["category"] == cat_filter]
    if prio_filter != "All Priorities":
        df_db = df_db[df_db["priority"] == prio_filter]
        
    st.markdown(f"**Showing {len(df_db)} matching tickets**")
    
    # Style priority tags in the dataframe
    def color_priority(val):
        if val == "High":
            return 'background-color: rgba(239, 68, 68, 0.15); color: #ef4444; font-weight: bold;'
        elif val == "Medium":
            return 'background-color: rgba(249, 115, 22, 0.15); color: #f97316; font-weight: bold;'
        elif val == "Low":
            return 'background-color: rgba(16, 185, 129, 0.15); color: #10b981; font-weight: bold;'
        return ''

    # Clean display dataframe
    df_disp = df_db[["ticket_id", "timestamp", "category", "priority", "confidence", "auto_escalate", "ticket_text"]]
    df_disp.columns = ["Ticket ID", "Timestamp", "Category", "Priority", "AI Confidence", "Escalated?", "Ticket Message"]
    
    # Display table styled
    st.dataframe(
        df_disp.style.map(color_priority, subset=["Priority"]),
        use_container_width=True,
        hide_index=True
    )
    
    # Download Button
    csv = df_disp.to_csv(index=False).encode('utf-8')
    st.download_button(
        label="📥 Export Filtered Report as CSV",
        data=csv,
        file_name=f"helixai_ticket_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
        mime="text/csv"
    )

# ----------------- 6. PORTFOLIO & PREP -----------------
elif active == "Portfolio & Prep":
    st.markdown("## 💡 Portfolio Showcase & Interview Preparation")
    st.markdown("Use these ready-to-use resources to showcase this system on your resume, LinkedIn, or prepare for technical interviews.")
    
    tab_res, tab_link, tab_qa = st.tabs(["📄 Resume Bullet Points", "🔗 LinkedIn Project Post", "🧠 Technical Interview Q&As"])
    
    with tab_res:
        st.markdown("### Copy-Pasteable Resume Highlights")
        st.markdown("Add these highly metric-focused bullets to your resume to highlight your NLP and full-stack capabilities:")
        for pt in RESUME_POINTS:
            st.markdown(f"- {pt}")
            
    with tab_link:
        st.markdown("### LinkedIn Project Post Template")
        st.markdown("Announce your accomplishment to your professional network. Copy the text below:")
        st.code(LINKEDIN_POST, language="text")
        
    with tab_qa:
        st.markdown("### AI/ML NLP Technical Interview Questions")
        st.markdown("Master the underlying engineering behind this platform. Expand each card to view professional developer responses:")
        for qa in INTERVIEW_QAS:
            with st.expander(f"❓ {qa['q']}"):
                st.markdown(f"**Answer:** {qa['a']}")

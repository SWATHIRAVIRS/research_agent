from dotenv import load_dotenv
load_dotenv()
import streamlit as st
import time
from agent.graph import run_agent
from agent.memory import memory_stats, clear_memory
 
# ─── Page Config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AI Research Agent",
    page_icon="🔬",
    layout="wide"
)
 
# ─── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        background: linear-gradient(90deg, #6366f1, #8b5cf6);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .stat-box {
        background: #1e1e2e;
        border-radius: 10px;
        padding: 15px;
        text-align: center;
        border: 1px solid #6366f1;
    }
    .source-chip {
        background: #2d2d3d;
        border-radius: 20px;
        padding: 4px 12px;
        font-size: 0.8rem;
        margin: 2px;
        display: inline-block;
    }
</style>
""", unsafe_allow_html=True)
 
# ─── Header ───────────────────────────────────────────────────────────────────
st.markdown('<p class="main-header">🔬 AI Research Agent</p>', unsafe_allow_html=True)
st.markdown("*Autonomous research powered by RAG + LangGraph + ChromaDB*")
st.divider()
 
# ─── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Agent Settings")
 
    max_loops = st.slider("Max Search Loops", min_value=1, max_value=6, value=4,
                          help="How many times the agent can search before giving up")
 
    st.divider()
    st.header("🧠 Memory Stats")
 
    stats = memory_stats()
    st.metric("Chunks in Memory", stats["total_chunks"])
 
    if st.button("🗑️ Clear Memory", use_container_width=True):
        clear_memory()
        st.success("Memory cleared!")
        st.rerun()
 
    st.divider()
    st.markdown("### 🏗️ Architecture")
    st.markdown("""
    1. **Query** → Embed with SentenceTransformer
    2. **ChromaDB** → Check existing memory
    3. **Tavily** → Search internet if needed
    4. **LangGraph** → ReAct decision loop
    5. **Gemini** → Generate final report
    """)
 
# ─── Example Questions ────────────────────────────────────────────────────────
st.markdown("### 💡 Try These Questions")
examples = [
    "What is the current state of AI agents in 2026?",
    "How does RAG work in large language models?",
    "What are the latest breakthroughs in quantum computing?",
    "Explain the difference between LangChain and LangGraph",
]
 
cols = st.columns(2)
for i, example in enumerate(examples):
    with cols[i % 2]:
        if st.button(example, use_container_width=True):
            st.session_state["question"] = example
 
# ─── Input ────────────────────────────────────────────────────────────────────
st.divider()
question = st.text_input(
    "🔎 Enter your research question",
    value=st.session_state.get("question", ""),
    placeholder="e.g. What is the future of electric vehicles in India?",
)
 
col1, col2 = st.columns([3, 1])
with col1:
    run_btn = st.button("🚀 Research Now", type="primary", use_container_width=True)
with col2:
    st.markdown("")
 
# ─── Run Agent ────────────────────────────────────────────────────────────────
if run_btn and question.strip():
 
    # Progress display
    progress_placeholder = st.empty()
    status_placeholder = st.empty()
 
    steps = [
        "🔍 Checking memory...",
        "🌐 Searching the internet...",
        "🤔 Evaluating context...",
        "✍️ Generating report...",
    ]
 
    with st.spinner("Agent is working..."):
        start_time = time.time()
 
        # Live status updates
        with progress_placeholder.container():
            st.info("🤖 Agent started! Watch the terminal for live logs.")
 
        try:
            result = run_agent(question)
            elapsed = round(time.time() - start_time, 1)
 
            progress_placeholder.empty()
 
            # ─── Display Results ──────────────────────────────────────────────
            st.success(f"✅ Research complete in {elapsed} seconds!")
 
            # Stats row
            c1, c2, c3 = st.columns(3)
            with c1:
                st.metric("⏱️ Time Taken", f"{elapsed}s")
            with c2:
                st.metric("🔄 Search Loops", result.get("loop_count", 0))
            with c3:
                st.metric("📄 Sources Found", len(result.get("sources", [])))
 
            st.divider()
 
            # Report
            st.markdown("## 📋 Research Report")
            report = result.get("final_report", "No report generated.")
            st.markdown(report)
 
            st.divider()
 
            # Sources
            sources = result.get("sources", [])
            if sources:
                st.markdown("### 🔗 Sources Used")
                for source in sources:
                    st.markdown(f"- [{source}]({source})")
 
            # Context chunks used
            with st.expander("🧩 View Raw Context Chunks"):
                chunks = result.get("context_chunks", [])
                for i, chunk in enumerate(chunks[:5]):
                    st.markdown(f"**Chunk {i+1}:**")
                    st.text(chunk[:300] + "..." if len(chunk) > 300 else chunk)
                    st.divider()
 
        except Exception as e:
            progress_placeholder.empty()
            st.error(f"❌ Agent error: {str(e)}")
            st.markdown("**Troubleshooting:**")
            st.markdown("- Check your `.env` file has valid API keys")
            st.markdown("- Make sure all packages are installed: `pip install -r requirements.txt`")
 
elif run_btn and not question.strip():
    st.warning("⚠️ Please enter a research question first!")
 
# ─── Footer ───────────────────────────────────────────────────────────────────
st.divider()
st.markdown(
    "<center><small>Built with LangGraph + ChromaDB + Tavily + Gemini | Portfolio Project</small></center>",
    unsafe_allow_html=True
)
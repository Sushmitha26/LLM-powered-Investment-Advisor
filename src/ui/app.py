import streamlit as st
import requests
import sys
import os
from pathlib import Path
from dotenv import load_dotenv
import altair as alt

load_dotenv()

# Add project root to sys.path to resolve 'src' imports
project_root = Path(__file__).resolve().parent.parent.parent
sys.path.append(str(project_root))

from src.rag.document_store import load_raw_documents, chunk_documents
from src.rag.pipeline import RAGPipeline
from src.fraud.service import run_fraud_analysis_for_ticker

# Constants
API_URL = "http://localhost:8000"

st.set_page_config(page_title="Investment Advisor Assistant", layout="wide")

@st.cache_resource
def get_rag_pipeline() -> RAGPipeline:
    """
    Load PDFs, chunk them, build a RAGPipeline, and cache the result.
    This runs only once (or when dependencies change) to avoid re-indexing.
    """
    # 1. Load Documents
    with st.spinner("Loading financial reports..."):
        # No base_path passed -> inferred relative to document_store.py
        docs = load_raw_documents()
        
    if not docs:
        st.error("No PDF reports found under data/raw/reports. RAG functionality will be unavailable.")
        # Return an empty pipeline or handle gracefully
        pipeline = RAGPipeline()
        return pipeline

    # 2. Chunk Documents
    chunks = chunk_documents(docs, chunk_size=1500, overlap=200)

    # 3. Limit Chunks to avoid token limits / high costs
    MAX_CHUNKS = 400
    if len(chunks) > MAX_CHUNKS:
        st.info(f"Limiting indexing to first {MAX_CHUNKS} chunks (out of {len(chunks)}) to save costs.")
        chunks = chunks[:MAX_CHUNKS]
    
    # 4. Build Vector Store
    pipeline = RAGPipeline()
    with st.spinner(f"Indexing {len(chunks)} text chunks..."):
        pipeline.build_vector_store(chunks)
        
    return pipeline

def main():
    st.title("🤖 LLM-Powered Investment Advisor")
    st.markdown("Ask questions about company fundamentals, check investment scores, and detect anomalies.")

    # Sidebar for controls
    st.sidebar.header("Configuration")
    
    # Initialize RAG Pipeline (Cached)
    rag = None
    try:
        rag = get_rag_pipeline()
    except Exception as e:
        st.error(f"Failed to initialize RAG pipeline: {e}")

    # Main Interface
    tab1, tab2, tab3 = st.tabs(["💬 Chat / Q&A", "📈 Investment Score", "⚠️ Fraud Detection"])

    # --- Tab 1: Q&A ---
    with tab1:
        st.header("Financial Q&A")
        
        ticker_input_qa = st.text_input("Enter Ticker for Q&A (e.g., AAPL):", value="AAPL")
        ticker_qa_norm = ticker_input_qa.strip().upper() if ticker_input_qa else None
        
        st.markdown(f"**Current Context:** {ticker_qa_norm if ticker_qa_norm else 'All Companies'}")
        
        user_question = st.text_input("Ask a question about the company:")
        
        if st.button("Ask Question"):
            if not user_question:
                st.warning("Please enter a question.")
            elif not rag:
                st.error("RAG pipeline is not available.")
            else:
                try:
                    with st.spinner("Thinking..."):
                        # Call RAG pipeline directly
                        answer = rag.answer_question(
                            question=user_question, 
                            ticker=ticker_qa_norm, 
                            k=4
                        )
                    
                    st.markdown("### Answer:")
                    st.write(answer)
                    
                except Exception as e:
                    st.error(f"Error calling LLM: {e}")

    # --- Tab 2: Investment Score ---
    with tab2:
        st.header("Investment Analysis")
        st.markdown("*Coming in Phase 2: Connection to InvestmentScoringModel*")
        
        score_ticker = st.text_input("Enter Ticker for Scoring:", value="AAPL", key="score_ticker")
        
        if st.button("Analyze Fundamentals"):
            st.info("Investment scoring module not yet connected in UI.")

    # --- Tab 3: Fraud Detection ---
    with tab3:
        st.header("Fraud / Pump-and-Dump Detection Demo")
        
        st.markdown("""
        Select a preset case study or enter a custom ticker.
        The system analyzes price/volume anomalies using Isolation Forest (dynamic Z-score thresholding) and a simple Rule-Based Pump Flag.
        """)
        
        # Presets
        presets = {
            "JAMN – classic pump-and-dump example": {
                "ticker": "JAMN",
                "start": "2010-01-01",
                "end": "2012-12-31",
                "pump_start": "2011-01-01",
                "pump_end": "2011-09-30"
            },
            "OST – Chinese tech pump-and-dump example": {
                "ticker": "OST",
                "start": "2025-04-01",
                "end": "2025-09-30",
                "pump_start": "2025-05-15",
                "pump_end": "2025-07-15"
            },
            "SMLP – normal small-cap baseline": {
                "ticker": "SMLP",
                "start": "2023-01-01",
                "end": "2025-10-31",
                "pump_start": None,
                "pump_end": None
            },
            "SNDL – normal small-cap baseline": {
                "ticker": "SNDL",
                "start": "2023-01-01",
                "end": "2025-10-31",
                "pump_start": None,
                "pump_end": None
            }
        }
        
        selected_preset = st.selectbox("Choose a Case Study:", list(presets.keys()))
        case_data = presets[selected_preset]
        
        col1, col2 = st.columns(2)
        with col1:
            fraud_ticker = st.text_input("Ticker:", value=case_data["ticker"], key="fraud_ticker")
        with col2:
            st.text(f"Date Range: {case_data['start']} to {case_data['end']}")
            
        if st.button("Run Fraud Analysis"):
            try:
                with st.spinner(f"Analyzing {fraud_ticker}..."):
                    start_date = case_data["start"]
                    end_date = case_data["end"]
                    p_start = case_data["pump_start"]
                    p_end = case_data["pump_end"]
                    
                    result = run_fraud_analysis_for_ticker(
                        ticker=fraud_ticker,
                        start=start_date,
                        end=end_date,
                        pump_start=p_start,
                        pump_end=p_end,
                        use_cache=True 
                    )
                
                if result.total_points == 0:
                    st.warning(f"No data found for {fraud_ticker}.")
                else:
                    # Metrics
                    m1, m2, m3 = st.columns(3)
                    m1.metric("Total Data Points", result.total_points)
                    m2.metric("Total Anomalies", result.total_anomalies)
                    m3.metric("Anomaly Ratio", f"{result.anomaly_ratio:.1%}")
                    
                    if result.in_pump_window_count is not None:
                        st.divider()
                        st.markdown("### Evaluation vs Known Pump Window")
                        c1, c2, c3 = st.columns(3)
                        c1.metric("Anomalies in Window", result.in_pump_window_count)
                        
                        prec_str = f"{result.precision_window:.1%}" if result.precision_window is not None else "N/A"
                        rec_str = f"{result.recall_window:.1%}" if result.recall_window is not None else "N/A"
                        
                        c2.metric("Precision (vs Window)", prec_str)
                        c3.metric("Recall (vs Window)", rec_str)
                        
                        if result.in_pump_window_count > 5:
                            st.warning("⚠️ High number of anomalies detected during known pump window.")
                    
                    # Chart
                    st.subheader("Price & Anomalies")
                    
                    # Altair Chart
                    base = alt.Chart(result.anomalies_df.reset_index()).encode(
                        x=alt.X('Date:T', axis=alt.Axis(title='Date'))
                    ).properties(
                        width='container',
                        height=400
                    )
                    
                    # Line for Price
                    line = base.mark_line(color='blue', opacity=0.6).encode(
                        y=alt.Y('Close:Q', axis=alt.Axis(title='Close Price')),
                        tooltip=['Date', 'Close']
                    )
                    
                    # Red dots for Model Anomalies
                    anomalies = base.mark_circle(color='red', size=60, opacity=0.8).encode(
                        y='Close:Q',
                        tooltip=['Date', 'Close', 'anomaly_score']
                    ).transform_filter(
                        alt.datum.is_anomaly == 1
                    )
                    
                    # Orange/Yellow points for Rule-Based Flags
                    rule_flags = base.mark_point(shape='triangle-up', color='orange', size=100, fill='orange').encode(
                        y='Close:Q',
                        tooltip=['Date', 'Close', 'return', 'vol_zscore_20d']
                    ).transform_filter(
                        alt.datum.is_rule_pump == 1
                    )
                    
                    # Legends (Hack via creating dummy points or just text description)
                    st.altair_chart(line + anomalies + rule_flags, use_container_width=True)
                    
                    st.markdown("""
                    **Legend:**
                    - 🔵 **Blue Line**: Close Price
                    - 🔴 **Red Dot**: Model Anomaly (Isolation Forest, Z-score > 2.5)
                    - 🔶 **Orange Triangle**: Rule-Based Pump Flag (Return > 40% & Vol Z > 3.0)
                    """)

            except Exception as e:
                st.error(f"Analysis failed: {e}")

if __name__ == "__main__":
    main()

import streamlit as st
from engine import process_pdf, ask_question

# Web Page Configuration
st.set_page_config(
    page_title="AI PDF Assistant", 
    page_icon="📄", 
    layout="centered"
)

st.title("📄 AI PDF Document Assistant")
st.markdown("Upload a PDF and ask questions about its content.")

# Step 1: File Uploader
uploaded_file = st.file_uploader("Upload your PDF document", type="pdf")

if uploaded_file is not None:
    # Use session_state to store the vectorstore so it doesn't re-process on every click
    if "vectorstore" not in st.session_state:
        with st.spinner("Analyzing PDF... This may take a moment."):
            try:
                st.session_state.vectorstore = process_pdf(uploaded_file)
                st.success("Document processed successfully!")
            except Exception as e:
                st.error(f"Error processing PDF: {e}")

    # Step 2: Chat Interface
    if "vectorstore" in st.session_state:
        st.divider()
        user_query = st.text_input("Enter your question about the document:")
        
        if user_query:
            with st.spinner("AI is searching for the answer..."):
                try:
                    response = ask_question(st.session_state.vectorstore, user_query)
                    
                    st.markdown("### AI Answer:")
                    st.write(response["answer"])
                    
                    # Optional: Show relevant sources from the PDF
                    with st.expander("View Source Context"):
                        for doc in response["context"]:
                            st.info(doc.page_content)
                except Exception as e:
                    st.error(f"Error generating answer: {e}")

# Sidebar Info
with st.sidebar:
    st.header("About")
    st.info("This tool uses LangChain and GPT-4o to analyze your PDF documents in real-time.")
    if st.button("Clear Session"):
        st.session_state.clear()
        st.rerun()
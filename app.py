import streamlit as st
import PyPDF2
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from fpdf import FPDF
import json
import os
import re

# Secure API Key Loading
try:
    # For Streamlit Cloud deployment
    api_key = st.secrets["GOOGLE_API_KEY"]
except:
    # Fallback to environment variable for local development
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        st.error("⚠️ API Key not found. Please configure it in Streamlit secrets or environment variables.")
        st.stop()

os.environ["GOOGLE_API_KEY"] = api_key


def get_llm():
    """Initialize the Gemini Model."""
    try:
        return ChatGoogleGenerativeAI(
            model="gemini-2.5-flash", 
            temperature=0.5,
            convert_system_message_to_human=True
        )
    except Exception as e:
        st.error(f"Error initializing AI: {e}. Check your API Key configuration.")
        return None

def extract_text_from_pdf(uploaded_file):
    """Extracts raw text from the uploaded PDF file."""
    reader = PyPDF2.PdfReader(uploaded_file)
    text = ""
    for page in reader.pages:
        text += page.extract_text() or ""
    return text

def clean_json_string(text):
    """
    Cleans the raw string returned by the AI to ensure it's valid JSON.
    Removes markdown backticks if present.
    """
    text = text.strip()
    if "```" in text:
        pattern = r"```json(.*?)```" if "json" in text else r"```(.*?)```"
        match = re.search(pattern, text, re.DOTALL)
        if match:
            text = match.group(1).strip()
    return text

def generate_questions(text, num_questions, q_type, llm):
    """
    Sends the text to Gemini and retrieves a JSON list of questions.
    """
    
    prompt_template = """
    You are an expert educational assistant. Your goal is to generate a quiz based on the provided text.
    
    Text content:
    {text}
    
    Instructions:
    1. Generate exactly {num_questions} questions.
    2. The question type must be: {q_type}.
    3. If type is "Mixed", generate a combination of Multiple Choice, True/False, and Fill in the Blanks.
    4. Return the output STRICTLY as a valid JSON array of objects.
    
    Specific Rules for "Fill in the Blanks":
    - The 'question' field MUST contain the sentence with the missing word replaced by underscores inside the text (e.g., "The capital of France is ______").
    - Do NOT provide options for Fill in the Blanks.
    
    JSON Structure per question:
    {{
        "type": "Multiple Choice" | "True/False" | "Fill in the Blanks",
        "question": "The actual question text with blanks if needed...",
        "options": ["Option 1", "Option 2", "Option 3", "Option 4"] (Required for MCQ/TrueFalse. Empty list for Fill in the Blanks),
        "answer": "The correct answer"
    }}
    
    Important:
    - Do not add any markdown formatting.
    - Output only the raw JSON array.
    """
    
    prompt = PromptTemplate(
        input_variables=["text", "num_questions", "q_type"],
        template=prompt_template
    )
    
    chain = prompt | llm
    
    try:
        response = chain.invoke({
            "text": text[:30000], 
            "num_questions": num_questions,
            "q_type": q_type
        })
        
        content = response.content
        cleaned_content = clean_json_string(content)
        return json.loads(cleaned_content)
        
    except Exception as e:
        st.error(f"Error parsing AI response: {e}")
        return []

def create_pdf(questions):
    """Generates a downloadable PDF from the questions."""
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    pdf.set_font("Arial", size=12)
    
    pdf.set_font("Arial", "B", 16)
    pdf.cell(200, 10, txt="Generated Quiz", ln=True, align='C')
    pdf.ln(10)
    
    for i, q in enumerate(questions, 1):
        pdf.set_font("Arial", "B", 12)
        
        q_text = f"{i}. {q['question']}".encode('latin-1', 'replace').decode('latin-1')
        pdf.multi_cell(0, 10, txt=q_text)
        
        pdf.set_font("Arial", size=11)
        
        if q['type'] in ['Multiple Choice', 'True/False']:
            for idx, opt in enumerate(q.get('options', []), 1):
                opt_clean = str(opt).encode('latin-1', 'replace').decode('latin-1')
                pdf.cell(0, 8, txt=f"   {idx}. {opt_clean}", ln=True)
        
        pdf.ln(5) 
        
    pdf.add_page()
    pdf.set_font("Arial", "B", 14)
    pdf.cell(0, 10, txt="Answer Key", ln=True)
    pdf.ln(5)
    pdf.set_font("Arial", size=11)
    
    for i, q in enumerate(questions, 1):
        ans_text = f"{i}. {q['answer']}".encode('latin-1', 'replace').decode('latin-1')
        pdf.cell(0, 8, txt=ans_text, ln=True)
        
    return pdf.output(dest='S').encode('latin-1')


st.set_page_config(page_title="AI MCQ Generator", layout="wide")

st.title("🤖 AI-Assisted MCQ Generator from PDF")
st.markdown("Upload a PDF, select your preferences.")

with st.sidebar:
    st.header("⚙️ Configuration")
    
    uploaded_file = st.file_uploader("Upload PDF Document", type=["pdf"])
    
    st.divider()
    
    num_questions = st.number_input("Number of Questions", min_value=1, max_value=50, value=5)
    
    question_type = st.selectbox(
        "Question Type",
        ["Multiple Choice", "True/False", "Fill in the Blanks", "Mixed"]
    )
    
    submit_button = st.button("Generate Quiz", type="primary")

if submit_button:
    if not uploaded_file:
        st.warning("⚠️ Please upload a PDF file to begin.")
    else:
        llm = get_llm()

        if llm:
            with st.spinner("🤖 Analyzing text and crafting questions..."):
                text = extract_text_from_pdf(uploaded_file)
                
                questions = generate_questions(text, num_questions, question_type, llm)
                
                if questions:
                    st.success(f"✅ Successfully generated {len(questions)} questions!")
                    st.divider()
                    
                    st.subheader("📝 Quiz Preview")
                    
                    for i, q in enumerate(questions, 1):
                        st.markdown(f"##### {i}. {q['question']}")
                        
                        if q['type'] in ["Multiple Choice", "True/False"]:
                            for idx, opt in enumerate(q.get('options', []), 1):
                                st.write(f"&nbsp;&nbsp;&nbsp;{idx}. {opt}")
                        
                        with st.expander(f"Show Answer (Type: {q['type']})"):
                            st.write(f"**Correct Answer:** {q['answer']}")
                        
                        st.markdown("---")
                    
                    pdf_bytes = create_pdf(questions)
                    st.download_button(
                        label="📥 Download Quiz as PDF",
                        data=pdf_bytes,
                        file_name="generated_quiz.pdf",
                        mime="application/pdf"
                    )
                else:
                    st.error("❌ Failed to generate questions. The text might be too short or the PDF unreadable.")

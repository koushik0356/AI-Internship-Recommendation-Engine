import fitz  # PyMuPDF
import pytesseract
from PIL import Image
import spacy
import io

# Load the spaCy model once
try:
    nlp = spacy.load("en_core_web_sm")
except OSError:
    # This is to help users who might not have downloaded it yet.
    print("Downloading spaCy model 'en_core_web_sm'...")
    spacy.cli.download("en_core_web_sm")
    nlp = spacy.load("en_core_web_sm")

# Optional: If tesseract is not in the system's PATH, you can uncomment the following line
# and set the path to your tesseract executable.
# pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'

def extract_text_from_image(image):
    """Extracts text from a PIL Image object."""
    try:
        return pytesseract.image_to_string(image)
    except Exception as e:
        print(f"Error during OCR: {e}")
        return ""

def summarize_text(text, num_sentences=5):
    """
    Generates a more intelligent extractive summary from a block of text by weighting
    sentences based on resume-specific features.
    """
    if not text or not text.strip():
        return ""

    doc = nlp(text)
    sents = list(doc.sents)

    if len(sents) <= num_sentences:
        return " ".join([sent.text for sent in sents])

    # --- Feature Engineering ---

    # 1. Keywords for sections and their weights
    section_keywords = {
        "experience": ["experience", "employment", "history", "work"],
        "education": ["education", "academic", "qualifications"],
        "skills": ["skills", "abilities", "competencies"],
        "projects": ["projects", "portfolio"],
        "summary": ["summary", "objective", "profile"]
    }
    section_weights = {
        "summary": 1.5,
        "experience": 1.5,
        "projects": 1.2,
        "skills": 1.1,
        "education": 1.0,
        "default": 0.8
    }

    # 2. Action verbs and other keywords
    action_verbs = [
        "managed", "led", "developed", "created", "implemented", "designed",
        "architected", "analyzed", "researched", "achieved", "improved", "optimized"
    ]
    
    sentence_scores = {}
    current_section = "default"
    
    for i, sent in enumerate(sents):
        score = 0
        sent_text_lower = sent.text.lower()

        # --- Scoring Logic ---

        # a. Check for section headers
        # Simple check: if a sentence is short and contains a section keyword, it might be a header.
        if len(sent) < 5:
            for section, keywords in section_keywords.items():
                if any(keyword in sent_text_lower for keyword in keywords):
                    current_section = section
                    score -= 10 # Penalize the header itself from being in the summary
                    break
        
        # b. Base score from section weight
        score += section_weights.get(current_section, 0.8)

        # c. Score based on action verbs and keywords
        if any(verb in sent_text_lower for verb in action_verbs):
            score += 1.0

        # d. Score based on Named Entities (ORG, GPE, DATE are often important in resumes)
        score += 0.1 * len([ent for ent in sent.ents if ent.label_ in ["ORG", "GPE", "DATE"]])

        # e. Score based on sentence length (favor medium-length sentences)
        if 10 < len(sent) < 30:
            score += 0.5

        # f. Positional score (slight bonus for being earlier in the document)
        score += 1.0 / (i + 1)

        sentence_scores[sent] = score

    # --- Summarization ---

    # Get the top N sentences
    summarized_sentences = sorted(sentence_scores, key=sentence_scores.get, reverse=True)[:num_sentences]
    
    # Preserve original order of sentences in the summary
    final_sentences = sorted(summarized_sentences, key=lambda s: s.start)
    
    return " ".join([sent.text.strip() for sent in final_sentences])


def process_resume(file_path):
    """
    Processes a resume file (PDF or Image), extracts text, and returns a summary.
    Returns the full extracted text and its summary.
    """
    full_text = ""
    try:
        # Check if it's a PDF
        if file_path.lower().endswith('.pdf'):
            doc = fitz.open(file_path)
            for page_num in range(len(doc)):
                page = doc.load_page(page_num)
                text = page.get_text()
                if text and text.strip():
                    full_text += text + "\n"
                else:
                    pix = page.get_pixmap()
                    img_data = pix.tobytes("png")
                    image = Image.open(io.BytesIO(img_data))
                    full_text += extract_text_from_image(image) + "\n"
            doc.close()
        # Assume it's an image otherwise (e.g., png, jpg, jpeg)
        else:
            image = Image.open(file_path)
            full_text = extract_text_from_image(image)
            
    except Exception as e:
        print(f"Error processing file {file_path}: {e}")
        return "", "" # Return empty strings on error

    if not full_text.strip():
        print(f"Could not extract any text from {file_path}")
        return "", ""

    summary = summarize_text(full_text)
    
    # The calling function might not need the full text, but we return it for flexibility.
    return full_text, summary

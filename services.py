import os
import json
import base64
from io import BytesIO
from typing import List, Dict, Any
from datetime import datetime
import re
from PIL import Image, ExifTags
import assemblyai as aai
import google.generativeai as genai
from google.generativeai.types import GenerationConfig
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.messages import HumanMessage
from dotenv import load_dotenv
from models import ComprehensiveImageAnalysis

load_dotenv()

# Configure APIs
AAI_API_KEY = os.getenv("ASSEMBLYAI_API_KEY")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
if AAI_API_KEY:
    aai.settings.api_key = AAI_API_KEY
if GOOGLE_API_KEY:
    genai.configure(api_key=GOOGLE_API_KEY)
    vision_model = genai.GenerativeModel('gemini-2.5-flash')
else:
    vision_model = None

# ============================================
# IMAGE PROCESSING UTILITIES (from app.py)
# ============================================

def analyze_image_comprehensive_service(img_data: dict, temperature: float = 0.2) -> dict:
    """
    Analyze image to generate BOTH specific tags and a narrative description simultaneously.
    """
    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        temperature=temperature,
    )
    structured_llm = llm.with_structured_output(
        schema=ComprehensiveImageAnalysis.model_json_schema(),
        method="json_schema"
    )
    prompt = """
    You are a Field Technician taking quick, factual notes on a property site. 
    Your analysis must be returned in a STRICT JSON format.
    Provide a JSON output with exactly two fields:
    1. "assessment_tags": A dictionary of visible features and their specific condition.
       - Keys must be specific (e.g., "Wall (North)", "Kitchen Flooring").
       - Values must describe condition (e.g., "Freshly painted", "Water damage visible").
       
    2. "generated_description": A **concise and conversational note** (approx. 80-100 words).
       - **Tone is critical:** Write this as a simple, direct note a user would jot down quickly.
       - Focus on the main features and mention if the condition is good, or note any obvious issues.
       - **Avoid** formal language like "This report details..." or "Overall, the area presents in excellent condition."
       - **Example Tone:** "Living room view. Everything looks pretty clean here. Has a gas fireplace with nice tile. The built-in shelves are a good feature. No major issues to report.
    """
    # 3. Prepare Image and Invoke
    img_b64 = encode_image(img_data['image'])
    message = HumanMessage(
        content=[
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": f"data:image/png;base64,{img_b64}"}
        ]
    )    
    response = structured_llm.invoke([message])
    return response

def get_image_creation_date(image: Image.Image) -> str:
    """Extracts the date and time from image EXIF metadata."""
    try:
        exif_data = image._getexif()
        if not exif_data:
            return "No metadata found"
        for tag_id, value in exif_data.items():
            tag_name = ExifTags.TAGS.get(tag_id, tag_id)
            if tag_name == 'DateTimeOriginal':
                return str(value)
            if tag_name == 'DateTime':
                return str(value)
        return "Date not found in metadata"
    except Exception:
        return "Metadata unreadable"

def encode_image(image: Image.Image) -> str:
    """Encode image to base64 string"""
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode()

def process_uploaded_image(file_bytes: bytes, filename: str) -> dict:
    """Process uploaded image and extract metadata"""
    original_img = Image.open(BytesIO(file_bytes))
    timestamp = get_image_creation_date(original_img)
    img_rgb = original_img.convert("RGB")
    return {
        'image': img_rgb,
        'name': filename,
        'timestamp': timestamp,
        'size': len(file_bytes),
        'dimensions': img_rgb.size
    }

# ============================================
# PROPERTY COMPARISON SERVICES (from app.py)
# ============================================

def compare_property_images_service(processed_images: List[dict], temperature: float = 0.1) -> dict:
    """
    Compare multiple property images and detect visual changes.
    
    Args:
        processed_images: List of processed image dictionaries
        temperature: Analysis sensitivity (0.0-1.0)
    
    Returns:
        Dictionary with comparison results
    """
    from models import PropertyComparison
    # Initialize Gemini LLM with structured output
    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        temperature=temperature,
    )
    structured_llm = llm.with_structured_output(
        schema=PropertyComparison.model_json_schema(),
        method="json_schema"
    )
    # Build metadata string for prompt
    image_meta_str = "\n".join([
        f"Image {i+1} ({d['name']}): Taken at {d['timestamp']}" 
        for i, d in enumerate(processed_images)
    ])
    num_images = len(processed_images)
    # Property comparison prompt
    prompt = f"""
You are a friendly property inspector helping someone understand what's changed in their property. Speak naturally, like you're having a conversation with a friend or client - not writing a technical report.

**IMAGE INFORMATION:**
{image_meta_str}

**IMPORTANT - CAMERA ANGLES:**
These {num_images} images show the same property from different angles. Before mentioning anything, make sure it's a real change and not just because the camera moved to a different spot.

**What counts as a REAL change:**
- New damage like cracks, holes, or broken things
- New dirt, stains, or spills
- New trash or items left behind
- Something actually added or removed from the room
- Actual repairs or renovations done
- Real color changes (like fresh paint)
- New maintenance problems (peeling paint, water damage, etc.)

**What's NOT a real change (don't mention these):**
- Things looking different because of lighting or shadows
- Objects appearing or disappearing just because they're not in frame
- Furniture looking different from another angle
- Colors looking different due to lighting
- Size differences because the camera is closer or farther away

**HOW TO RESPOND:**
Write in a natural, conversational way. Use everyday language like you're explaining this to someone in person.

For example:
- Instead of: "Structural deterioration observed in the northwest quadrant"
- Say: "I noticed some damage on the left side of the room"

- Instead of: "Accumulation of refuse and debris documented"
- Say: "There's some trash and clutter left in the corner"

- Instead of: "Surface discoloration detected on vertical substrate"
- Say: "The wall has some new stains on it"

Return your analysis as JSON with these fields (but write the content conversationally):

{{
  "overall_condition_change": "improved/deteriorated/maintained/mixed - explain in simple terms",
  "similarity_score": number (0-100, where 100 means identical),
  
  "damages_found": [
      {{
         "damaged_item": "what's damaged (in plain English)",
         "damage_description": "explain what happened in a conversational way",
         "location": "where it is (describe naturally: 'near the window', 'on the left wall', etc.)",
         "visible_in": "which photo shows it"
      }}
  ],
  "dirt_and_stains": ["describe each stain or dirty spot conversationally"],
  "garbage_and_debris": ["describe trash or items left behind naturally"],
  "color_changes": [
      {{
         "area": "what area changed color",
         "original_color": "what it was before",
         "new_color": "what it is now",
         "description": "explain the change conversationally"
      }}
  ],
  
  "added_objects": ["list new items in plain language"],
  "removed_objects": ["list items that are gone"],
  "moved_objects": ["list items that were relocated"],
  
  "surface_changes": ["describe any changes to floors, walls, ceilings naturally"],
  "maintenance_issues": ["describe issues that need fixing conversationally"],
  
  "cleanliness_comparison": "compare cleanliness between the photos like you're talking to someone",
  "structural_observations": ["mention any structural things you notice, in plain English"],
  "environmental_differences": ["mention lighting, temperature signs, etc. naturally"],
  
  "notable_differences": ["highlight the most important changes in conversational language"],
  "summary": "Give a friendly, comprehensive summary of what changed. Talk like you're explaining this to a friend. Use everyday language and be clear about what's different between the photos.",
  "recommendations": ["suggest what to do about the changes, in a helpful conversational tone"]
}}

Remember: 
- Write like you're talking to someone, not writing a technical document
- Use simple, everyday words
- Be specific but friendly
- Only mention real changes, not camera angle differences
- Be helpful and clear

Output ONLY the JSON, no additional text before or after.
"""
    # Build message content with all images
    message_content = [{"type": "text", "text": prompt}]
    for img_data in processed_images:
        img_b64 = encode_image(img_data['image'])
        message_content.append({
            "type": "image_url",
            "image_url": f"data:image/png;base64,{img_b64}"
        })
    message = HumanMessage(content=message_content)
    # Run analysis
    response = structured_llm.invoke([message])
    return response

def analyze_single_image_service(img_data: dict, temperature: float = 0.2) -> dict:
    """
    Analyze a single property image and return assessment tags.
    
    Args:
        img_data: Processed image dictionary
        temperature: Analysis creativity (lower is more factual)
    
    Returns:
        Dictionary with assessment tags
    """
    from models import SingleImageAssessment
    # Setup Gemini LLM
    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        temperature=temperature,
    )
    # Configure Structured Output
    structured_llm = llm.with_structured_output(
        schema=SingleImageAssessment.model_json_schema(),
        method="json_schema"
    )
    # Create Prompt
    prompt = """
You are an expert Property Insurance Adjuster and Home Inspector.

Analyze this single image strictly from a Property and Insurance perspective.
Identify every visible major component, structural element, appliance, or furniture piece.

For each item you identify, provide a value that describes:
1. Condition (Good, Damaged, Worn, New)
2. Material (if distinguishable)
3. Specific observations (e.g., "missing shingles", "water stains", "well maintained")

**Rules:**
- Keys should be specific (e.g., use "Kitchen Counter" instead of just "Counter").
- Values must be descriptive but concise.
- If you see damage, YOU MUST report it in the value.
- Ignore people or temporary clutter unless it's hazardous.

Output format must be a simple JSON dictionary: {"Feature Name": "Description/Condition"}
"""
    # Build Message
    img_b64 = encode_image(img_data['image'])
    message = HumanMessage(
        content=[
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": f"data:image/png;base64,{img_b64}"}
        ]
    )
    # Invoke AI
    response = structured_llm.invoke([message])
    return response

# ============================================
# WALKTHROUGH SERVICES (from main.py services.py)
# ============================================

def transcribe_audio_file(file_path: str) -> str:
    """Transcribe audio file using AssemblyAI"""
    if not AAI_API_KEY:
        raise ValueError("AssemblyAI API key not configured")
    try:
        transcriber = aai.Transcriber()
        transcript = transcriber.transcribe(file_path)
        return transcript.text if transcript.text else ""
    except Exception as e:
        print(f"Transcription error: {e}")
        raise Exception(f"Transcription failed: {str(e)}")

def classify_photos(photo_paths: List[str]) -> Dict[str, Any]:
    """
    Batch classify photos into Home Insurance claim categories using Gemini Vision.
    Returns dict with classifications array.
    """
    if not photo_paths:
        return {"classifications": []}
    if not GOOGLE_API_KEY or not vision_model:
        raise ValueError("Google API key not configured")
    images = []
    valid_indices = []  # Track which photos loaded successfully
    for idx, path in enumerate(photo_paths):
        try:
            if os.path.exists(path):
                img = Image.open(path)
                images.append(img)
                valid_indices.append(idx)
            else:
                print(f"Warning: Photo not found at {path}")
        except Exception as e:
            print(f"Warning: Could not load photo {path}: {e}")
    if not images:
        return {"classifications": []}
    classification_prompt = """Analyze these property insurance photos and classify each one into ONE of these categories:

CATEGORIES:
- Structural Damage (Walls, ceiling, roof, foundation cracks)
- Contents Damage (Furniture, appliances, personal items, tables)
- Liability Hazards (Trip hazards, exposed wiring, sharp edges, safety risks)
- Water & Mold (Leaks, stains, active moisture, mold growth)
- Maintenance & Wear (Peeling paint, dirty surfaces, normal wear and tear)
- Exterior (Siding, landscaping, fencing)
- Other

RULES:
1. If an item is broken furniture (like a table), it MUST be 'Contents Damage'.
2. If a surface is just dirty or stained but not structurally broken, it is 'Maintenance & Wear'.
3. Only use 'Liability Hazards' if the item poses an immediate threat to a person (e.g., exposed wire).

For each photo, respond in this EXACT JSON format:
{
  "classifications": [
    {
      "photo_index": 0,
      "category": "Contents Damage",
      "confidence": "high",
      "description": "Broken wooden table leg observed"
    }
  ]
}
IMPORTANT: Use "photo_index". Respond ONLY with valid JSON."""
    generation_config = GenerationConfig(
        temperature=0.1,  # Forces deterministic consistency (no randomness)
        top_p=1.0,
        max_output_tokens=2048,
    )
    try:
        content = [classification_prompt] + images
        safety_settings = [
            {"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_NONE"},
            {"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_NONE"},
            {"category": "HARM_CATEGORY_SEXUALLY_EXPLICIT", "threshold": "BLOCK_NONE"},
            {"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold": "BLOCK_NONE"},
        ]        
        response = vision_model.generate_content(
            content, 
            safety_settings=safety_settings,
            generation_config=generation_config 
        )        
        response_text = response.text.strip()
        if response_text.startswith('```'):
            response_text = re.sub(r'^```json?\s*', '', response_text)
            response_text = re.sub(r'\s*```$', '', response_text)
        classifications = json.loads(response_text)        
        corrected_classifications = []
        for item in classifications.get('classifications', []):
            photo_idx = item.get('photo_index', 0)
            if photo_idx < len(valid_indices):
                item['photo_index'] = valid_indices[photo_idx]
                corrected_classifications.append(item)
        return {"classifications": corrected_classifications}
        
    except Exception as e:
        print(f"Photo classification error: {e}")
        return {
            "classifications": [
                {
                    "photo_index": idx,
                    "category": "Other",
                    "confidence": "low",
                    "description": "Classification failed"
                }
                for idx in range(len(photo_paths))
            ]
        }
    
def map_voice_to_sections(transcript: str, photo_categories: Dict[str, Any]) -> Dict[str, List[str]]:
    """
    Map voice transcript segments to photo categories using AI.
    """
    if not transcript or not transcript.strip():
        return {}
    if not photo_categories:
        return {"General Notes": [transcript]}
    if not GOOGLE_API_KEY or not vision_model:
        return {"General Notes": [transcript]}
    categories_list = list(photo_categories.keys())
    prompt = f"""Map these voice notes to the most relevant construction categories.
Available categories:
{json.dumps(categories_list, indent=2)}
Voice transcript:
{transcript}
Return JSON in this format:
{{
  "mappings": [
    {{
      "segment": "voice sentence or phrase",
      "category": "category name from the list"
    }}
  ]
}}
Rules:
- Map each distinct observation to appropriate category
- Use exact category names from the list
- If nothing matches, use "General Notes"
- Respond ONLY with valid JSON, no markdown blocks"""
    try:
        safety_settings = [
            {"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_NONE"},
            {"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_NONE"},
            {"category": "HARM_CATEGORY_SEXUALLY_EXPLICIT", "threshold": "BLOCK_NONE"},
            {"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold": "BLOCK_NONE"},
        ]
        response = vision_model.generate_content(prompt, safety_settings=safety_settings)
        response_text = response.text.strip()
        # Clean markdown
        if response_text.startswith('```'):
            response_text = re.sub(r'^```json?\s*', '', response_text)
            response_text = re.sub(r'\s*```$', '', response_text)
        result = json.loads(response_text)
        voice_by_category = {}
        for item in result.get("mappings", []):
            cat = item.get("category", "General Notes")
            seg = item.get("segment", "")
            if seg:
                voice_by_category.setdefault(cat, []).append(seg)
        return voice_by_category
    except Exception as e:
        print(f"Voice mapping error: {e}")
        return {"General Notes": [transcript]}

def generate_companycam_report(grouped_photos: Dict, voice_by_category: Dict) -> str:
    """
    Generate CompanyCam-style professional report with sections.
    """
    if not GOOGLE_API_KEY or not vision_model:
        raise ValueError("Google API key not configured")
    # Build structured payload for AI
    sections_payload = []
    for category, photos in grouped_photos.items():
        sections_payload.append({
            "category": category,
            "photo_count": len(photos),
            "photo_descriptions": [p.get("description", "") for p in photos],
            "voice_notes": voice_by_category.get(category, [])
        })
    # Add categories that only have voice notes
    for category, notes in voice_by_category.items():
        if category not in grouped_photos:
            sections_payload.append({
                "category": category,
                "photo_count": 0,
                "photo_descriptions": [],
                "voice_notes": notes
            })
    final_prompt = f"""You are writing a professional construction walkthrough report.
Use ONLY this structured input:
{json.dumps(sections_payload, indent=2)}
Instructions:
- Start with ## Executive Summary (2-3 sentences overview)
- For each category with content:
  - Use heading: ## 🔧 [Category Name]
  - Write 3-5 professional bullet points based on photos and voice notes
  - Add marker: [PHOTO_REF:Category Name] on a NEW LINE after the section
- End with ## Action Items and Next Steps
- Be professional and concise
- No filler content or hallucinations
- Only report what's in the data provided
Format in clean markdown."""
    try:
        response = vision_model.generate_content(final_prompt)
        return response.text
    except Exception as e:
        print(f"Report generation error: {e}")
        raise Exception(f"Report generation failed: {str(e)}")

def generate_full_report(categorized_photos: Dict, all_transcripts: str) -> Dict[str, Any]:
    """
    Main orchestration function:
    1. Group photos by category
    2. Map voice to categories
    3. Generate final report
    Returns dict with report_text and structured_data
    """
    # Group photos by category
    grouped_photos = {}
    for classification in categorized_photos.get('classifications', []):
        category = classification.get('category', 'Other')
        if category not in grouped_photos:
            grouped_photos[category] = []
        grouped_photos[category].append(classification)
    # Map voice to categories
    voice_by_category = map_voice_to_sections(all_transcripts, grouped_photos)
    # Generate report body
    report_body = generate_companycam_report(grouped_photos, voice_by_category)
    # Add header
    header = f"""# ✨ AI Walkthrough Report
**Date:** {datetime.now().strftime('%B %d, %Y at %I:%M %p')}  
**Photos Captured:** {sum(len(photos) for photos in grouped_photos.values())}  
**Categories:** {len(grouped_photos)}  
---
""" 
    full_report = header + report_body
    return {
        "report_text": full_report,
        "categorized_photos": grouped_photos,
        "voice_by_category": voice_by_category,
        "categories": list(grouped_photos.keys())
    }

def analyze_timeline_and_damage(img_data: dict, temperature: float = 0.1) -> dict:
    """
    Analyzes image to generate both timeline note and damage details in one pass.
    """
    from pydantic import BaseModel, Field
    from typing import Optional
    # Define the schema strictly for the LLM to fill
    class AIAnalysisResult(BaseModel):
        short_note: str = Field(..., description="A crisp, 5-10 word note. E.g., 'Exterior front view - good condition' or 'Garage - minor cracks detected'")
        has_damage: bool
        damage_type: Optional[str] = Field(None, description="One word: Crack, Hail, Mold, Rust. Null if no damage.")
        severity: Optional[str] = Field(None, description="Low, Medium, High. Null if no damage.")
        location: str = Field(..., description="The area shown, e.g., 'Garage', 'Roof', 'Patio'")
    # Configure Gemini
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=temperature)
    structured_llm = llm.with_structured_output(schema=AIAnalysisResult.model_json_schema(), method="json_schema")
    prompt = """
    Analyze this property photo for an insurance timeline.
    1. Identify the area (Garage, Roof, Patio, etc.).
    2. Check strictly for physical damage (Cracks, Hail, Water).
    3. Generate a 'short_note':
       - If Good: "[Area] - [positive condition]" (e.g., "Backyard - well maintained")
       - If Damaged: "[Area] - [damage description]" (e.g., "Roof - hail marks detected")
    4. If damage is found, classify Type and Severity.
    """
    img_b64 = encode_image(img_data['image'])
    message = HumanMessage(
        content=[
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": f"data:image/png;base64,{img_b64}"}
        ]
    )
    return structured_llm.invoke([message])
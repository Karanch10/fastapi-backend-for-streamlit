from fastapi import FastAPI, UploadFile, File, HTTPException, Depends, BackgroundTasks, Form
from fastapi.responses import JSONResponse, FileResponse, StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.orm import Session
from pathlib import Path
import shutil
import os
import uuid
from typing import List
from datetime import datetime, timezone, timedelta

# Import database components
from database import get_db, init_db, Walkthrough, MediaItem, Transcript

# Import services
import services
from pdf_service import generate_pdf_from_walkthrough

# Import Pydantic models
from models import (
    # Property Comparison Models
    ImageMetadata,
    PropertyComparison,
    AnalysisResponse,
    SingleImageAssessment,
    ComprehensiveImageAnalysis,
    SessionStartResponse,
    FileUploadResponse,
    TranscriptionResponse,
    WalkthroughSessionResponse,
    WalkthroughDetailResponse,
    ReportResponse,
    ManualNoteRequest,
    ErrorResponse,
    MediaItemResponse,
    TranscriptResponse,
    DamageMeta,
    DamageAnalysisItem,
    TimelineItem,
    PropertyHistoryResponse,
)

# Initialize database tables
init_db()

# Create FastAPI app
app = FastAPI(
    title="AI Property Comparison & Walkthrough API",
    description="Unified API for property comparison analysis and construction walkthrough reports",
    version="2.0.0"
)

IST = timezone(timedelta(hours=5, minutes=30))

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Setup local storage directory
UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True)

# File validation settings
MAX_FILE_SIZE = 50 * 1024 * 1024  # 50MB
ALLOWED_IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".heic"}
ALLOWED_AUDIO_TYPES = {".wav", ".mp3", ".m4a", ".ogg"}

# ============================================
# HELPER FUNCTIONS
# ============================================

def validate_file_size(file: UploadFile):
    """Check if file size is within limits"""
    file.file.seek(0, 2)  # Seek to end
    file_size = file.file.tell()
    file.file.seek(0)  # Reset to beginning
    if file_size > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=413,
            detail=f"File too large. Maximum size is {MAX_FILE_SIZE // (1024*1024)}MB"
        )
    return file_size

def get_file_extension(filename: str) -> str:
    """Get file extension in lowercase"""
    return Path(filename).suffix.lower()

def create_session_directory(session_id: str) -> Path:
    """Create directory for session files"""
    session_dir = UPLOAD_DIR / session_id
    session_dir.mkdir(exist_ok=True)
    return session_dir

def get_walkthrough_or_404(db: Session, session_id: str) -> Walkthrough:
    """Get walkthrough by ID or raise 404"""
    walkthrough = db.query(Walkthrough).filter(Walkthrough.id == session_id).first()
    if not walkthrough:
        raise HTTPException(status_code=404, detail="Session not found")
    return walkthrough

# ============================================
# ROOT & HEALTH CHECK ENDPOINTS
# ============================================

@app.get("/")
async def root():
    """Root endpoint with API information"""
    return {
        "status": "online",
        "message": "AI Property Comparison & Walkthrough API",
        "version": "2.0.0",
        "features": {
            "property_comparison": {
                "endpoints": ["/compare", "/compare/simple"],
                "description": "AI-powered property image comparison and analysis"
            },
            "walkthrough_reports": {
                "endpoints": ["/walkthrough/*"],
                "description": "Construction walkthrough report generation with voice transcription"
            },
            "tagger":{
                "endpoints": ["/analyze/tags"],
                "description": "Object and surrounding tagging"
            }
        },
        "documentation": "/docs"
    }

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat()
    }

# ============================================
# PROPERTY COMPARISON ENDPOINTS (from app.py)
# ============================================

@app.post("/compare", response_model=AnalysisResponse)
async def compare_property_images(
    images: List[UploadFile] = File(..., description="Property images to compare (minimum 2)"),
    temperature: float = Form(0.1, description="Analysis sensitivity (0.0-1.0)")
):
    """
    Compare multiple property images and detect visual changes.
    
    - **images**: Upload 2 or more property images
    - **temperature**: Analysis sensitivity (lower = better for angle detection)
    
    Returns detailed comparison results including damages, dirt, color changes, and more.
    """
    # Validation
    if len(images) < 2:
        raise HTTPException(
            status_code=400,
            detail="At least 2 images are required for comparison"
        )
    if temperature < 0.0 or temperature > 1.0:
        raise HTTPException(
            status_code=400,
            detail="Temperature must be between 0.0 and 1.0"
        )
    try:
        # Process all uploaded images
        processed_images = []
        image_metadata_list = []
        for uploaded_file in images:
            file_bytes = await uploaded_file.read()
            img_data = services.process_uploaded_image(file_bytes, uploaded_file.filename)
            processed_images.append(img_data)
            image_metadata_list.append(ImageMetadata(
                filename=img_data['name'],
                timestamp=img_data['timestamp'],
                size_bytes=img_data['size'],
                dimensions=img_data['dimensions']
            ))
        # Run comparison analysis
        response = services.compare_property_images_service(processed_images, temperature)
        # Build API response
        return AnalysisResponse(
            status="success",
            message="Property comparison completed successfully",
            images_analyzed=len(processed_images),
            image_metadata=image_metadata_list,
            comparison_results=PropertyComparison(**response),
            timestamp=datetime.now().isoformat()
        )
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error during analysis: {str(e)}"
        )

@app.post("/compare/simple")
async def compare_property_images_simple(
    images: List[UploadFile] = File(...),
    temperature: float = Form(0.1)
):
    """
    Simplified comparison endpoint returning just the comparison results.
    Use this for easier integration when you don't need the full response wrapper.
    """
    full_response = await compare_property_images(images, temperature)
    return full_response.comparison_results

@app.post("/analyze/tags", response_model=SingleImageAssessment)
async def analyze_single_image_tags(
    image: UploadFile = File(..., description="Single property image to analyze"),
    temperature: float = Form(0.2, description="Analysis creativity (lower is more factual)")
):
    """
    **Single Image Property Tagger**
    
    Uploads 1 image and returns a JSON dictionary of features and their conditions.
    Focused on Property Management and Insurance needs (Damage, Material, Quality).
    
    **Output Example:**
    ```json
    {
      "assessment_tags": {
        "Flooring": "Oak hardwood, slight scratches near entry",
        "Wall (North)": "Freshly painted, no visible cracks",
        "Window": "Double-pane, seal appears intact",
        "Ceiling": "Water stain visible in top right corner"
      }
    }
    ```
    """
    try:
        # Read and Process Image
        file_bytes = await image.read()
        img_data = services.process_uploaded_image(file_bytes, image.filename)
        # Analyze image
        response = services.analyze_single_image_service(img_data, temperature)
        return SingleImageAssessment(**response)
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error analyzing image: {str(e)}"
        )

@app.post("/analyze/comprehensive", response_model=ComprehensiveImageAnalysis)
async def analyze_image_comprehensive(
    image: UploadFile = File(..., description="Property image to analyze"),
    temperature: float = Form(0.2, description="Analysis creativity")
):
    """
    Analyzes an image to return both Tags and a Description Draft.
    """
    try:
        # 1. Read File
        file_bytes = await image.read()
        # 2. Process Image (standardize format)
        img_data = services.process_uploaded_image(file_bytes, image.filename)
        # 3. Call the new comprehensive service
        response = services.analyze_image_comprehensive_service(img_data, temperature)
        return ComprehensiveImageAnalysis(**response)
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error analyzing image: {str(e)}"
        )

BASE_API_URL = os.getenv("BASE_API_URL", "http://localhost:8000")

@app.post("/analyze/property-history", response_model=PropertyHistoryResponse)
async def analyze_property_history(
    image: UploadFile = File(..., description="Single property photo to analyze"),
    temperature: float = Form(0.1, description="Analysis precision"),
    db: Session = Depends(get_db)
):
    """
    **Property Photo Timeline & Damage Analysis**
    
    Upload a single photo and get:
    1. Timeline view with chronological note
    2. Detailed damage analysis (if damage detected)
    3. Stored in MongoDB with image
    """
    try:
        # Process Image
        file_bytes = await image.read()
        img_data = services.process_uploaded_image(file_bytes, image.filename)
        img_data['timestamp'] = datetime.now(IST).strftime("%Y-%m-%d %I:%M:%S %p")        
        # Convert image to base64 for MongoDB storage
        import base64
        from io import BytesIO
        buffer = BytesIO()
        img_data['image'].save(buffer, format="PNG")
        image_base64 = base64.b64encode(buffer.getvalue()).decode()
        # Run AI Analysis
        ai_result = services.analyze_timeline_and_damage(img_data, temperature)
        # Generate unique photo ID
        photo_id = f"photo_{uuid.uuid4().hex[:8]}"
        # Map severity to color
        severity_color_map = {"Low": "yellow", "Medium": "orange", "High": "red"}
        # Build Timeline Item
        timeline_item = TimelineItem(
            photo_id=photo_id,
            timestamp_raw=img_data['timestamp'],  # This will now use your IST string
            display_date=datetime.now(IST).strftime("%A, %B %d, %Y"), # Ensure display date is also IST
            image_url=f"/uploads/temp/{image.filename}",
            short_note=ai_result.get("short_note", "Property view"),
            is_damaged=ai_result.get("has_damage", False),
            damage_meta=DamageMeta(
                severity=ai_result["severity"],
                type=ai_result["damage_type"],
                severity_color=severity_color_map.get(ai_result["severity"], "gray")
            ) if ai_result.get("has_damage") else None
        )
        # Build Damage Analysis
        damage_analysis = []
        if ai_result.get("has_damage"):
            damage_analysis.append(DamageAnalysisItem(
                photo_ref_id=photo_id,
                damage_type=ai_result["damage_type"],
                severity=ai_result["severity"],
                severity_display_color=severity_color_map.get(ai_result["severity"], "gray"),
                location_context=ai_result["location"],
                analysis_description=ai_result["short_note"]
            ))
        # **STORE IN MONGODB**
        from database import store_property_analysis
        mongo_doc_id = store_property_analysis(
            image_data=img_data,
            timeline_item=timeline_item.dict(),
            damage_analysis=[item.dict() for item in damage_analysis],
            image_base64=image_base64
        )
        print(f"✅ Stored in MongoDB with ID: {mongo_doc_id}")
        return PropertyHistoryResponse(
            status="success",
            processed_count=1,
            timeline_view=[timeline_item],
            damage_analysis_view=damage_analysis
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Analysis failed: {str(e)}")   
     
# ============================================
# WALKTHROUGH ENDPOINTS (from main.py)
# ============================================

@app.post("/walkthrough/start", response_model=SessionStartResponse)
async def start_walkthrough(db: Session = Depends(get_db)):
    """
    Start a new walkthrough session.
    Creates database record and file storage directory.
    """
    try:

        ist_now = datetime.now(IST)

        # Create new walkthrough in database
        new_walkthrough = Walkthrough(
            id=str(uuid.uuid4()),
            status="active"
        )

        new_walkthrough.created_at = ist_now
        new_walkthrough.updated_at = ist_now

        db.add(new_walkthrough)
        db.commit()
        db.refresh(new_walkthrough)
        # Create file storage directory
        create_session_directory(new_walkthrough.id)
        return SessionStartResponse(
            session_id=new_walkthrough.id,
            created_at=ist_now.strftime("%Y-%m-%d %H:%M:%S"),
            message="Session started successfully",
            status="active"
        )
    except Exception as e:
        db.rollback()
        raise HTTPException(status_code=500, detail=f"Failed to create session: {str(e)}")

@app.post("/walkthrough/{session_id}/upload/photo", response_model=List[FileUploadResponse])
async def upload_photo(
    session_id: str,
    files: List[UploadFile] = File(...),  # Changed parameter name to 'files'
    db: Session = Depends(get_db)
):
    """
    Upload one or more photos to the walkthrough session.
    Validates file type and size, stores in database.
    """
    # Validate session exists
    walkthrough = get_walkthrough_or_404(db, session_id)
    
    responses = []
    
    for file in files:
        # Validate file type
        file_ext = get_file_extension(file.filename)
        if file_ext not in ALLOWED_IMAGE_TYPES:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid file type for {file.filename}. Allowed: {', '.join(ALLOWED_IMAGE_TYPES)}"
            )
        
        # Validate file size
        file_size = validate_file_size(file)
        
        try:
            # Generate unique filename
            unique_filename = f"{uuid.uuid4()}{file_ext}"
            session_dir = create_session_directory(session_id)
            file_path = session_dir / unique_filename
            
            # Save file to disk
            with open(file_path, "wb") as buffer:
                shutil.copyfileobj(file.file, buffer)
            
            # Store relative path in database
            relative_path = str(Path(session_id) / unique_filename)
            
            # Create database record
            media_item = MediaItem(
                walkthrough_id=session_id,
                file_type="photo",
                file_path=relative_path,
                original_filename=file.filename,
                file_size=file_size
            )
            db.add(media_item)
            db.commit()
            db.refresh(media_item)
            
            responses.append(FileUploadResponse(
                media_id=media_item.id,
                filename=file.filename,
                file_type="photo",
                status="uploaded",
                message="Photo uploaded successfully"
            ))
            
        except Exception as e:
            db.rollback()
            # Clean up file if database insert failed
            if file_path.exists():
                file_path.unlink()
            raise HTTPException(status_code=500, detail=f"Upload failed for {file.filename}: {str(e)}")
    
    # Update walkthrough timestamp once at the end
    walkthrough.updated_at = datetime.now(IST)
    db.commit()
    
    return responses

@app.post("/walkthrough/{session_id}/upload/audio", response_model=TranscriptionResponse)
async def upload_audio(
    session_id: str,
    file: UploadFile = File(...),
    background_tasks: BackgroundTasks = None,
    db: Session = Depends(get_db)
):
    """
    Upload audio file and transcribe it.
    Stores both audio file and transcript in database.
    """
    # Validate session exists
    walkthrough = get_walkthrough_or_404(db, session_id)
    # Validate file type
    file_ext = get_file_extension(file.filename)
    if file_ext not in ALLOWED_AUDIO_TYPES:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid file type. Allowed: {', '.join(ALLOWED_AUDIO_TYPES)}"
        )
    # Validate file size
    file_size = validate_file_size(file)
    try:
        # Generate unique filename
        unique_filename = f"audio_{uuid.uuid4()}{file_ext}"
        session_dir = create_session_directory(session_id)
        audio_path = session_dir / unique_filename
        # Save audio file
        with open(audio_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        # Transcribe audio (blocking for now - can be made async later)
        transcript_text = services.transcribe_audio_file(str(audio_path))
        if not transcript_text:
            raise Exception("Transcription returned empty text")
        # Store relative path
        relative_path = str(Path(session_id) / unique_filename)
        # Create transcript record
        transcript = Transcript(
            walkthrough_id=session_id,
            source_type="audio",
            text=transcript_text,
            audio_file_path=relative_path
        )
        db.add(transcript)
        walkthrough.updated_at = datetime.utcnow()
        db.commit()
        db.refresh(transcript)
        return TranscriptionResponse(
            transcript_id=transcript.id,
            text=transcript_text,
            text_length=len(transcript_text),
            status="transcribed"
        )
    except Exception as e:
        db.rollback()
        # Clean up file if processing failed
        if audio_path.exists():
            audio_path.unlink()
        raise HTTPException(status_code=500, detail=f"Audio processing failed: {str(e)}")

@app.post("/walkthrough/{session_id}/notes", response_model=TranscriptionResponse)
async def add_manual_notes(
    session_id: str,
    note_data: ManualNoteRequest,
    db: Session = Depends(get_db)
):
    """
    Add manual text notes to the walkthrough session.
    """
    # Validate session exists
    walkthrough = get_walkthrough_or_404(db, session_id)
    try:
        # Create transcript record for manual notes
        transcript = Transcript(
            walkthrough_id=session_id,
            source_type="manual",
            text=note_data.text
        )
        db.add(transcript)
        walkthrough.updated_at = datetime.utcnow()
        db.commit()
        db.refresh(transcript)
        return TranscriptionResponse(
            transcript_id=transcript.id,
            text=transcript.text,
            text_length=len(transcript.text),
            status="added"
        )
    except Exception as e:
        db.rollback()
        raise HTTPException(status_code=500, detail=f"Failed to add notes: {str(e)}")

@app.post("/walkthrough/{session_id}/generate", response_model=ReportResponse)
async def generate_report(
    session_id: str,
    db: Session = Depends(get_db)
):
    """
    Generate AI-powered walkthrough report.
    Classifies photos, maps voice notes, and creates structured report.
    """
    # Validate session exists
    walkthrough = get_walkthrough_or_404(db, session_id)
    # Get all media items (photos)
    media_items = db.query(MediaItem).filter(
        MediaItem.walkthrough_id == session_id,
        MediaItem.file_type == "photo"
    ).all()
    # Get all transcripts
    transcripts = db.query(Transcript).filter(
        Transcript.walkthrough_id == session_id
    ).all()
    if not media_items and not transcripts:
        raise HTTPException(
            status_code=400,
            detail="No data to generate report. Upload photos or add notes first."
        )
    try:
        # Update status to processing
        walkthrough.status = "processing"
        db.commit()
        # Step 1: Classify photos
        photo_paths = [str(UPLOAD_DIR / item.file_path) for item in media_items]
        classification_result = services.classify_photos(photo_paths)
        # Update media items with AI classifications
        for classification in classification_result.get('classifications', []):
            photo_idx = classification.get('photo_index', 0)
            if photo_idx < len(media_items):
                media_items[photo_idx].ai_category = classification.get('category')
                media_items[photo_idx].ai_description = classification.get('description')
                media_items[photo_idx].ai_confidence = classification.get('confidence')
        db.commit()
        # Step 2: Combine all transcripts
        full_transcript = "\n".join([t.text for t in transcripts])
        # Step 3: Generate full report
        report_data = services.generate_full_report(
            classification_result,
            full_transcript
        )
        # Step 4: Store report in database
        walkthrough.report_markdown = report_data['report_text']
        walkthrough.structured_data = {
            'categorized_photos': report_data['categorized_photos'],
            'voice_by_category': report_data['voice_by_category'],
            'categories': report_data['categories']
        }
        walkthrough.status = "completed"
        walkthrough.updated_at = datetime.utcnow()
        db.commit()
        db.refresh(walkthrough)
        return ReportResponse(
            walkthrough_id=session_id,
            status="completed",
            markdown_report=report_data['report_text'],
            photos_analyzed=len(media_items),
            categories_found=report_data['categories'],
            structured_data=walkthrough.structured_data
        )
    except Exception as e:
        db.rollback()
        walkthrough.status = "failed"
        db.commit()
        raise HTTPException(status_code=500, detail=f"Report generation failed: {str(e)}")

@app.get("/walkthrough/{session_id}", response_model=WalkthroughDetailResponse)
async def get_walkthrough_details(
    session_id: str,
    db: Session = Depends(get_db)
):
    """
    Get detailed information about a walkthrough session.
    Includes all media items, transcripts, and report if generated.
    """
    walkthrough = get_walkthrough_or_404(db, session_id)
    # Get all related data
    media_items = db.query(MediaItem).filter(MediaItem.walkthrough_id == session_id).all()
    transcripts = db.query(Transcript).filter(Transcript.walkthrough_id == session_id).all()
    return WalkthroughDetailResponse(
        id=walkthrough.id,
        created_at=walkthrough.created_at,
        updated_at=walkthrough.updated_at,
        status=walkthrough.status,
        media_items=[MediaItemResponse.from_orm(item) for item in media_items],
        transcripts=[TranscriptResponse.from_orm(t) for t in transcripts],
        report_markdown=walkthrough.report_markdown,
        structured_data=walkthrough.structured_data
    )

@app.get("/walkthroughs", response_model=List[WalkthroughSessionResponse])
async def list_walkthroughs(
    skip: int = 0,
    limit: int = 20,
    db: Session = Depends(get_db)
):
    """
    List all walkthrough sessions.
    Supports pagination.
    """
    walkthroughs = db.query(Walkthrough).order_by(
        Walkthrough.created_at.desc()
    ).offset(skip).limit(limit).all()
    result = []
    for wt in walkthroughs:
        photo_count = db.query(MediaItem).filter(
            MediaItem.walkthrough_id == wt.id,
            MediaItem.file_type == "photo"
        ).count()
        transcript_count = db.query(Transcript).filter(
            Transcript.walkthrough_id == wt.id
        ).count()
        result.append(WalkthroughSessionResponse(
            id=wt.id,
            created_at=wt.created_at,
            updated_at=wt.updated_at,
            status=wt.status,
            photo_count=photo_count,
            transcript_count=transcript_count,
            has_report=wt.report_markdown is not None
        ))
    return result

@app.get("/uploads/{session_id}/{filename}")
async def serve_uploaded_file(session_id: str, filename: str):
    """Serve uploaded media files"""
    file_path = UPLOAD_DIR / session_id / filename
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="File not found")
    return FileResponse(file_path)

@app.delete("/walkthrough/{session_id}")
async def delete_walkthrough(
    session_id: str,
    db: Session = Depends(get_db)
):
    """
    Delete a walkthrough session and all associated files.
    """
    walkthrough = get_walkthrough_or_404(db, session_id)
    try:
        # Delete physical files
        session_dir = UPLOAD_DIR / session_id
        if session_dir.exists():
            shutil.rmtree(session_dir)
        # Delete database record (cascade will delete related records)
        db.delete(walkthrough)
        db.commit()
        return {
            "status": "deleted",
            "message": f"Walkthrough {session_id} deleted successfully"
        }
    except Exception as e:
        db.rollback()
        raise HTTPException(status_code=500, detail=f"Deletion failed: {str(e)}")
    
@app.get("/walkthrough/{session_id}/report/download")
async def download_report(
    session_id: str,
    db: Session = Depends(get_db)
):
    """
    Download report as PDF with embedded photos.
    """
    walkthrough = get_walkthrough_or_404(db, session_id)
    if not walkthrough.report_markdown:
        raise HTTPException(
            status_code=400,
            detail="Report not generated yet. Call /generate first."
        )
    # Get all media items for this walkthrough (photos only, ordered by ID)
    media_items = db.query(MediaItem).filter(
        MediaItem.walkthrough_id == session_id,
        MediaItem.file_type == "photo"
    ).order_by(MediaItem.id).all()
    try:
        # Import PDF service
        from pdf_service import generate_pdf_from_walkthrough
        # Generate PDF in memory
        pdf_buffer = generate_pdf_from_walkthrough(walkthrough, media_items)
        # Create filename
        filename = f"walkthrough_report_{session_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
        # Return as streaming response
        return StreamingResponse(
            pdf_buffer,
            media_type="application/pdf",
            headers={
                "Content-Disposition": f"attachment; filename={filename}"
            }
        )
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"PDF generation failed: {str(e)}"
        )

# ============================================
# RUN APPLICATION
# ============================================

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
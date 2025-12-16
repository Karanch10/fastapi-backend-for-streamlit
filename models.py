from pydantic import BaseModel, Field
from typing import List, Optional, Dict
from datetime import datetime

# ============================================
# PROPERTY COMPARISON MODELS (from app.py)
# ============================================

class ImageMetadata(BaseModel):
    """Metadata for uploaded images"""
    filename: str
    timestamp: str
    size_bytes: int
    dimensions: tuple[int, int]

class VisualChange(BaseModel):
    """Represents any visual change detected in the property"""
    change_type: str
    object_or_area: str
    location: str
    description: str
    severity: Optional[str] = None
    image_reference: Optional[str] = None

class DamageDetail(BaseModel):
    """Detailed information about physical damage found in the property"""
    damaged_item: str
    damage_description: str
    location: str
    visible_in: Optional[str] = None

class ColorChange(BaseModel):
    """Represents color or tone changes in property surfaces or areas"""
    area: str
    original_color: Optional[str] = None
    new_color: Optional[str] = None
    description: str

class PropertyComparison(BaseModel):
    """Complete property comparison analysis with all visual changes detected"""
    overall_condition_change: str
    similarity_score: int
    damages_found: List[DamageDetail]
    dirt_and_stains: List[str]
    garbage_and_debris: List[str]
    color_changes: List[ColorChange]
    added_objects: List[str]
    removed_objects: List[str]
    moved_objects: List[str]
    surface_changes: List[str]
    maintenance_issues: List[str]
    cleanliness_comparison: str
    structural_observations: List[str]
    environmental_differences: List[str]
    notable_differences: List[str]
    summary: str
    recommendations: List[str]

class AnalysisResponse(BaseModel):
    """API response with comparison results and metadata"""
    status: str
    message: str
    images_analyzed: int
    image_metadata: List[ImageMetadata]
    comparison_results: PropertyComparison
    timestamp: str

class SingleImageAssessment(BaseModel):
    """
    AI assessment of a single property image.
    Returns key-value pairs where:
    - Key = The object or area (e.g., 'Roof', 'Flooring', 'Wall')
    - Value = Detailed condition description (e.g., 'Water damage visible in corner', 'Hardwood, good condition')
    """
    assessment_tags: Dict[str, str] = Field(
        ..., 
        description="Dictionary of property features and their condition descriptions."
    )

class ComprehensiveImageAnalysis(BaseModel):
    """
    Combined analysis returning both structured tags and a narrative description.
    """
    assessment_tags: Dict[str, str] = Field(
        ..., 
        description="Dictionary of property features and their condition."
    )
    generated_description: str = Field(
        ..., 
        description="A concise (100-150 word) AI summary of the image condition."
    )
    
# ============================================
# WALKTHROUGH MODELS (from main.py)
# ============================================

class SessionStartResponse(BaseModel):
    """Response when starting a new walkthrough session"""
    session_id: str
    created_at: str
    message: str
    status: str

class FileUploadResponse(BaseModel):
    """Response after uploading a file"""
    media_id: int
    filename: str
    file_type: str
    status: str
    message: str

class TranscriptionResponse(BaseModel):
    """Response after transcribing audio or adding notes"""
    transcript_id: int
    text: str
    text_length: int
    status: str

class ManualNoteRequest(BaseModel):
    """Request body for adding manual notes"""
    text: str

class ReportResponse(BaseModel):
    """Response after generating a report"""
    walkthrough_id: str
    status: str
    markdown_report: str
    photos_analyzed: int
    categories_found: List[str]
    structured_data: Optional[Dict] = None

class MediaItemResponse(BaseModel):
    """Media item response model"""
    id: int
    walkthrough_id: str
    file_type: str
    file_path: str
    original_filename: Optional[str]
    file_size: Optional[int]
    ai_category: Optional[str]
    ai_description: Optional[str]
    ai_confidence: Optional[str]
    created_at: datetime
    
    class Config:
        from_attributes = True

class TranscriptResponse(BaseModel):
    """Transcript response model"""
    id: int
    walkthrough_id: str
    source_type: str
    text: str
    audio_file_path: Optional[str]
    created_at: datetime
    
    class Config:
        from_attributes = True

class WalkthroughSessionResponse(BaseModel):
    """Summary response for a walkthrough session"""
    id: str
    created_at: datetime
    updated_at: Optional[datetime]
    status: str
    photo_count: int
    transcript_count: int
    has_report: bool

class WalkthroughDetailResponse(BaseModel):
    """Detailed response for a walkthrough session"""
    id: str
    created_at: datetime
    updated_at: Optional[datetime]
    status: str
    media_items: List[MediaItemResponse]
    transcripts: List[TranscriptResponse]
    report_markdown: Optional[str]
    structured_data: Optional[Dict]

class DamageMeta(BaseModel):
    """Metadata for damage if detected"""
    severity: str = Field(..., description="Severity level: Low, Medium, High")
    type: str = Field(..., description="Type of damage: Crack, Hail Damage, Water Stain, etc.")
    severity_color: str = Field(..., description="UI color suggestion: yellow, orange, red")

class TimelineItem(BaseModel):
    """Single item for the Timeline View"""
    photo_id: str
    timestamp_raw: str
    display_date: str
    image_url: str
    short_note: str
    is_damaged: bool
    damage_meta: Optional[DamageMeta] = None

class DamageAnalysisItem(BaseModel):
    """Single item for the Detailed Damage Analysis View"""
    photo_ref_id: str
    damage_type: str
    severity: str
    severity_display_color: str
    location_context: str
    analysis_description: str

class PropertyHistoryResponse(BaseModel):
    """Main API Response Model"""
    status: str
    processed_count: int
    timeline_view: List[TimelineItem]
    damage_analysis_view: List[DamageAnalysisItem]

class ErrorResponse(BaseModel):
    """Error response model"""
    status: str
    message: str
    detail: Optional[str] = None
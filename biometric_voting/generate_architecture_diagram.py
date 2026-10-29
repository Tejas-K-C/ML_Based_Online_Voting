import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, ArrowStyle
import os

def create_diagram(output_path="system_architecture.png"):
    fig, ax = plt.subplots(figsize=(16, 11), dpi=300)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis('off')
    
    # Background: Pure white
    fig.patch.set_facecolor('#FFFFFF')
    ax.set_facecolor('#FFFFFF')

    # Helper function to draw standard B&W engineering boxes
    def draw_box(x, y, w, h, title, subtitle_list=None, bg_color='#FFFFFF', border_color='#000000', border_width=1.2, is_subgraph=False, linestyle='-'):
        if is_subgraph:
            rect = patches.Rectangle((x, y), w, h, linewidth=border_width, edgecolor=border_color, 
                                     facecolor=bg_color, linestyle=linestyle, zorder=1)
            ax.add_patch(rect)
            # Label at top left inside subgraph
            ax.text(x + 1.2, y + h - 2.2, title, fontsize=10, fontweight='bold', 
                    family='sans-serif', color='#000000', va='top', ha='left', zorder=2)
        else:
            rect = patches.Rectangle((x, y), w, h, linewidth=border_width, edgecolor=border_color, 
                                     facecolor=bg_color, linestyle=linestyle, zorder=3)
            ax.add_patch(rect)
            
            # Title
            if subtitle_list:
                # Title on top inside the box with a subtle separator line or bold header
                ax.text(x + w/2, y + h - 1.8, title, fontsize=9.5, fontweight='bold', 
                        family='sans-serif', color='#000000', va='center', ha='center', zorder=4)
                
                # Thin divider line
                ax.plot([x, x + w], [y + h - 3.4, y + h - 3.4], color='#000000', linewidth=0.8, zorder=4)
                
                # Content lines
                line_y = y + h - 5.2
                for item in subtitle_list:
                    ax.text(x + 1.2, line_y, item, fontsize=7.8, family='sans-serif', 
                            color='#000000', va='center', ha='left', zorder=4)
                    line_y -= 2.2
            else:
                ax.text(x + w/2, y + h/2, title, fontsize=9, fontweight='bold', 
                        family='sans-serif', color='#000000', va='center', ha='center', zorder=4)

    # Helper function to draw crisp B&W arrows
    def draw_arrow(start, end, label=None, label_pos=0.5, label_offset=(0, 0), connectionstyle="arc3,rad=0.0", linestyle='-'):
        ax.annotate(
            '', xy=end, xytext=start,
            arrowprops=dict(
                arrowstyle='->,head_width=0.25,head_length=0.4',
                color='#000000',
                lw=1.1,
                linestyle=linestyle,
                connectionstyle=connectionstyle
            ),
            zorder=5
        )
        if label:
            mid_x = start[0] + (end[0] - start[0]) * label_pos + label_offset[0]
            mid_y = start[1] + (end[1] - start[1]) * label_pos + label_offset[1]
            ax.text(mid_x, mid_y, label, fontsize=7.2, family='sans-serif', 
                    ha='center', va='center', color='#000000',
                    bbox=dict(boxstyle='square,pad=0.2', facecolor='#FFFFFF', edgecolor='#000000', lw=0.6),
                    zorder=6)

    # ==================== 1. PRESENTATION LAYER ====================
    draw_box(4, 84, 92, 12, "1. PRESENTATION TIER (CLIENT INTERFACE / WEB BROWSER)", is_subgraph=True, border_width=1.5, linestyle='--')
    
    draw_box(6, 85.5, 20, 7.5, "Voter Enrolment View", ["- Endpoint: /register", "- Multi-modal data capture", "- Aadhaar format validation"])
    draw_box(29, 85.5, 20, 7.5, "Authentication View", ["- Endpoint: /authenticate", "- Live camera & mic feeds", "- Real-time score feedback"])
    draw_box(52, 85.5, 20, 7.5, "Ballot Voting View", ["- Endpoint: /vote", "- Secure candidate ballot", "- Single-vote protection"])
    draw_box(75, 85.5, 19, 7.5, "Admin Analytics View", ["- Endpoint: /results", "- Live turnout statistics", "- Tally aggregation"])

    # ==================== 2. APPLICATION CONTROLLER LAYER ====================
    draw_box(4, 67, 92, 13, "2. APPLICATION CONTROLLER TIER (FLASK BACKEND - app.py)", is_subgraph=True, border_width=1.5, linestyle='--')
    
    draw_box(6, 68.5, 43, 8.5, "HTTP Routing & Session Controller", [
        "- Dynamic URL Dispatcher & Session State Management",
        "- 12-Digit Aadhaar Syntax & Uniqueness Validation",
        "- Post-Authentication One-Time Voting Token Gate"
    ])
    
    draw_box(52, 68.5, 42, 8.5, "Biometric Pipeline Orchestrator", [
        "- Sequential Biometric Acquisition Coordinator",
        "- Duplicate Biometric Detection Pipeline Trigger",
        "- Comprehensive Security Audit Logging Dispatcher"
    ])

    # Connect Layer 1 to Layer 2
    draw_arrow((16, 85.5), (16, 77), label="POST Data", label_offset=(0, 0))
    draw_arrow((39, 85.5), (39, 77), label="Auth Request", label_offset=(0, 0))
    draw_arrow((62, 85.5), (62, 77), label="Cast Vote", label_offset=(0, 0))
    draw_arrow((84.5, 85.5), (84.5, 77), label="Fetch Stats", label_offset=(0, 0))
    
    draw_arrow((49, 72.75), (52, 72.75), label="Pipeline Invocation")

    # ==================== 3. BIOMETRIC EXTRACTION ENGINES ====================
    draw_box(4, 46.5, 92, 17, "3. BIOMETRIC FEATURE EXTRACTION TIER (InsightFace / Librosa / Minutiae)", is_subgraph=True, border_width=1.5, linestyle='--')
    
    draw_box(6, 48, 28, 12.5, "Face Processing Module", [
        "File: modules/face_module.py",
        "- OpenCV frame acquisition",
        "- InsightFace (buffalo_l ArcFace)",
        "- 512-D facial feature embeddings",
        "- Cosine similarity metric (0-100%)",
        "- Anti-duplicate face registration gate"
    ])
    
    draw_box(36, 48, 28, 12.5, "Voice Processing Module", [
        "File: modules/voice_module.py",
        "- 16kHz WAV audio stream capture",
        "- FFT & 40-band Mel-Filterbank",
        "- MFCC acoustic feature vectors",
        "- Spectral distance calculation",
        "- Anti-duplicate voice enrolment check"
    ])
    
    draw_box(66, 48, 28, 12.5, "Fingerprint Module (Dual Mode)", [
        "File: modules/fingerprint_module.py",
        "- Hardware: R305/ZFM via pyfingerprint",
        "- Software: ORB keypoint descriptor",
        "- Feature matching & score generation",
        "- Minutiae characteristic extraction",
        "- Sensor connection fallback handler"
    ])

    # Connect Layer 2 to Layer 3
    draw_arrow((56, 68.5), (20, 60.5), label="Raw Video", connectionstyle="arc3,rad=0.08")
    draw_arrow((73, 68.5), (50, 60.5), label="Raw Audio", connectionstyle="arc3,rad=0.0")
    draw_arrow((87, 68.5), (80, 60.5), label="FP Stream", connectionstyle="arc3,rad=-0.08")

    # ==================== 4. INTELLIGENT FUSION & DECISION TIER ====================
    draw_box(4, 26, 92, 17, "4. MULTI-MODAL FUSION & CLASSIFICATION TIER", is_subgraph=True, border_width=1.5, linestyle='--')
    
    draw_box(6, 27.5, 41, 12.5, "Machine Learning Classifier", [
        "File: modules/ml_model.py",
        "- Supervised Random Forest Classifier",
        "- Feature Input: [Face, FP, Voice, Aadhaar_Match]",
        "- Classifies: Authentic (1) vs Imposter (0)",
        "- Generates Probability Confidence Score (ML_Conf)",
        "- Trained on multi-modal synthetic distributions"
    ])
    
    draw_box(52, 27.5, 42, 12.5, "Tri-Modal Decision Fusion Unit", [
        "File: modules/fusion.py",
        "- Weighted Linear Fusion Model:",
        "  Score = 0.50*Face + 0.25*FP + 0.25*Voice",
        "- Multi-Criteria Threshold Verification:",
        "  Condition 1: Fused_Score >= FUSION_THRESHOLD (60%)",
        "  Condition 2: ML_Prediction == 1 & ML_Conf >= 0.70",
        "- Generates Final Binary Decision & Reason Logs"
    ])

    # Connect Layer 3 to Layer 4
    draw_arrow((20, 48), (18, 40), label="Face Score")
    draw_arrow((50, 48), (28, 40), label="Voice Score")
    draw_arrow((80, 48), (38, 40), label="FP Score")

    draw_arrow((20, 48), (56, 40), label="Face Score", connectionstyle="arc3,rad=-0.12")
    draw_arrow((50, 48), (70, 40), label="Voice Score")
    draw_arrow((80, 48), (84, 40), label="FP Score")

    draw_arrow((47, 33.75), (52, 33.75), label="ML Pred & Conf")

    # ==================== 5. PERSISTENCE & NOTIFICATION LAYER ====================
    draw_box(4, 2, 92, 20.5, "5. PERSISTENCE & NOTIFICATION TIER", is_subgraph=True, border_width=1.5, linestyle='--')

    draw_box(6, 3.5, 27, 16, "SMTP Notification Subsystem", [
        "File: modules/email_module.py",
        "- Standard SMTP email dispatcher",
        "- Instantaneous Security Alerts:",
        "  * Enrolment confirmation receipt",
        "  * Biometric login notification",
        "  * Cryptographic voting confirmation",
        "- Anti-spoofing alert system"
    ])

    draw_box(36, 3.5, 33, 16, "MySQL Relational Database", [
        "File: database/db.py (Schema Tables):",
        "1. voters (Enrolment Register):",
        "   - voter_id, name, aadhaar, email",
        "   - face_encoding, face_snapshot (BLOB)",
        "   - fingerprint_data, voice_encoding (BLOB)",
        "   - has_voted (BOOLEAN)",
        "2. votes (Ballot Tally):",
        "   - vote_id, voter_id, candidate, voted_at",
        "3. auth_logs (Security Audit Trail):",
        "   - log_id, aadhaar, scores, result, time"
    ])

    draw_box(72, 3.5, 22, 16, "Artifact & Model Storage", [
        "Local Storage Repository:",
        "- models/:",
        "  * voter_auth_rf_model.joblib",
        "- datasets/:",
        "  * /faces (Reference images)",
        "  * /voices (Reference audio)",
        "  * /fingerprints (Templates)"
    ])

    # Connect Layer 4 to Layer 5
    draw_arrow((60, 27.5), (20, 19.5), label="Send Security Alerts", connectionstyle="arc3,rad=0.08")
    draw_arrow((73, 27.5), (52, 19.5), label="Write Audit Logs & Votes")
    draw_arrow((86, 27.5), (83, 19.5), label="Load ML Weights")

    # Header and Title
    ax.text(50, 98.5, "MULTI-MODAL BIOMETRIC ELECTRONIC VOTING SYSTEM (MB-EVS)", 
            fontsize=13, fontweight='bold', family='sans-serif', ha='center', va='top', color='#000000')
    ax.text(50, 96.7, "Complete System Architecture & End-to-End Data Flow Specification", 
            fontsize=9, fontstyle='italic', family='sans-serif', ha='center', va='top', color='#000000')

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='#FFFFFF')
    print(f"[SUCCESS] Architecture diagram saved to: {output_path}")

if __name__ == "__main__":
    create_diagram("biometric_voting_architecture.png")

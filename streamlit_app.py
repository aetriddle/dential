import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import numpy as np
import cv2
from PIL import Image
import json
from pathlib import Path
import tempfile
import sys
import time

# Add src to path for imports
sys.path.append(str(Path(__file__).parent / "src"))

from src.infer_complete_pipeline import run_complete_pipeline


# Page configuration
st.set_page_config(
    page_title="Dental Pipeline",
    page_icon="🦷",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main {
        padding: 2rem;
    }
    .stAlert > div {
        padding: 0.5rem;
        border-radius: 0.5rem;
    }
    .upload-text {
        font-size: 1.2rem;
        font-weight: bold;
        margin-bottom: 1rem;
    }
    .result-section {
        margin: 1rem 0;
        padding: 1rem;
        border-radius: 0.5rem;
        background-color: #f0f2f6;
    }
    .tooth-card {
        border: 1px solid #ddd;
        border-radius: 0.5rem;
        padding: 1rem;
        margin: 0.5rem 0;
        background-color: white;
    }
    .disease-item {
        background-color: #e8f4fd;
        border-left: 4px solid #1f77b4;
        padding: 0.5rem;
        margin: 0.25rem 0;
        border-radius: 0.25rem;
    }
    .metric-card {
        background-color: white;
        padding: 1rem;
        border-radius: 0.5rem;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        text-align: center;
    }
    .st-emotion-cache-1v0mbdj > img {
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        max-height: 500px;
        object-fit: contain;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_models():
    """Load the required models (cached for performance)."""
    try:
        # Check if model files exist
        tooth_det_weights = Path("runs/detect/best.pt")
        tooth_cls_weights = Path("runs/cls32/cls32_best.pt")
        disease_weights = Path("runs/detect_disease/best.pt")
        
        if not tooth_det_weights.exists():
            st.error(f"❌ Tooth detection model not found: {tooth_det_weights}")
            return None, None, None
            
        if not tooth_cls_weights.exists():
            st.error(f"❌ Tooth classification model not found: {tooth_cls_weights}")
            return None, None, None
            
        if not disease_weights.exists():
            st.error(f"❌ Disease detection model not found: {disease_weights}")
            return None, None, None
        
        return tooth_det_weights, tooth_cls_weights, disease_weights
        
    except Exception as e:
        st.error(f"❌ Error loading models: {e}")
        return None, None, None


def process_image_with_pipeline(image_file, tooth_det_weights, tooth_cls_weights, disease_weights, 
                               tooth_conf, disease_conf):
    """Process uploaded image through the complete pipeline."""
    tmp_path = None
    try:
        # Reset file pointer to beginning
        image_file.seek(0)
        
        # Get file extension
        file_extension = Path(image_file.name).suffix.lower()
        if not file_extension:
            file_extension = ".png"
        
        # Create a more robust temporary file path
        import uuid
        temp_filename = f"streamlit_upload_{uuid.uuid4().hex}{file_extension}"
        tmp_path = Path(tempfile.gettempdir()) / temp_filename
        
        # Write the file data
        with open(tmp_path, 'wb') as f:
            f.write(image_file.read())
        
        # Verify the file was created and has content
        if not tmp_path.exists() or tmp_path.stat().st_size == 0:
            raise FileNotFoundError(f"Temporary file was not created properly: {tmp_path}")
        
        # Test if the image can be loaded
        try:
            test_image = Image.open(tmp_path)
            test_image.verify()
            # Reopen for actual use (verify() closes the file)
            test_image = Image.open(tmp_path)
            test_image.close()
        except Exception as img_error:
            raise ValueError(f"Invalid image file: {img_error}")
        
        # Create persistent output directory for Streamlit
        output_dir = Path("streamlit_results")
        output_dir.mkdir(exist_ok=True)
        
        # Run the complete pipeline
        results = run_complete_pipeline(
            img_path=tmp_path,
            tooth_det_weights=tooth_det_weights,
            tooth_cls_weights=tooth_cls_weights,
            disease_weights=disease_weights,
            conf_thres=tooth_conf,
            disease_conf_thres=disease_conf,
            out_dir=output_dir,
        )
        
        return results
            
    except Exception as e:
        st.error(f"❌ Error processing image: {e}")
        import traceback
        st.error(f"Full error: {traceback.format_exc()}")
        return None
    finally:
        # Clean up temporary file
        if tmp_path and tmp_path.exists():
            try:
                tmp_path.unlink()
            except Exception:
                pass  # Ignore cleanup errors


def process_image_alternative(image_file, tooth_det_weights, tooth_cls_weights, disease_weights, 
                             tooth_conf, disease_conf):
    """Alternative processing method using PIL and numpy directly."""
    try:
        # Reset file pointer
        image_file.seek(0)
        
        # Load image directly with PIL
        pil_image = Image.open(image_file)
        
        # Convert to RGB if necessary
        if pil_image.mode != 'RGB':
            pil_image = pil_image.convert('RGB')
        
        # Convert to numpy array
        import numpy as np
        image_array = np.array(pil_image)
        
        # Create a temporary file with a more reliable method
        import uuid
        temp_filename = f"streamlit_alt_{uuid.uuid4().hex}.png"
        temp_path = Path(tempfile.gettempdir()) / temp_filename
        
        # Save the processed image
        pil_image.save(temp_path, 'PNG')
        
        # Verify the saved file
        if not temp_path.exists() or temp_path.stat().st_size == 0:
            raise FileNotFoundError(f"Could not save temporary image: {temp_path}")
        
        # Create persistent output directory for Streamlit
        output_dir = Path("streamlit_results")
        output_dir.mkdir(exist_ok=True)
        
        # Run the complete pipeline
        results = run_complete_pipeline(
            img_path=temp_path,
            tooth_det_weights=tooth_det_weights,
            tooth_cls_weights=tooth_cls_weights,
            disease_weights=disease_weights,
            conf_thres=tooth_conf,
            disease_conf_thres=disease_conf,
            out_dir=output_dir,
        )
        
        return results
            
    except Exception as e:
        st.error(f"❌ Alternative processing failed: {e}")
        return None
    finally:
        # Clean up temporary file
        if 'temp_path' in locals() and temp_path.exists():
            try:
                temp_path.unlink()
            except Exception:
                pass


def create_visualization_from_results(image_file, merged_teeth, unmatched_diseases):
    """Create a visualization directly from results data as a backup."""
    try:
        # Handle different types of image_file (file object or path)
        if hasattr(image_file, 'seek'):
            # It's a file object - read the data first
            image_file.seek(0)
            image_data = image_file.read()
            from io import BytesIO
            pil_image = Image.open(BytesIO(image_data))
        else:
            # It's a path
            pil_image = Image.open(image_file)
        
        # Convert to OpenCV format
        import cv2
        import numpy as np
        image_array = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
        
        # Get image dimensions for scaling
        height, width = image_array.shape[:2]
        
        # Calculate scaling factors for better visibility
        scale_factor = max(0.8, min(width, height) / 1500)  # More conservative scaling
        line_thickness = 2  # Keep thin lines to avoid hiding teeth
        font_scale = max(0.6, 0.8 * scale_factor)  # Readable but not too large
        font_thickness = max(1, int(2 * scale_factor))
        
        # Disease colors (BGR format for OpenCV)
        disease_colors = {
            'Cavity': (0, 0, 255),      # Red
            'Fillings': (0, 255, 0),    # Green  
            'Impacted Tooth': (255, 0, 0),  # Blue
            'Implant': (0, 255, 255)    # Yellow
        }
        
        # Draw merged teeth with their diseases
        for tooth in merged_teeth:
            x, y, w, h = map(int, tooth["bbox_xywh"])
            
            # Draw tooth bounding box in bright green with thick lines
            cv2.rectangle(image_array, (x, y), (x + w, y + h), (0, 255, 0), line_thickness)
            
            # Create tooth label with better formatting
            if "cls_prob" in tooth and tooth["cls_prob"] is not None:
                tooth_label = f"T{tooth['FDI']} (det:{tooth['det_conf']:.2f} cls:{tooth['cls_prob']:.2f})"
            else:
                tooth_label = f"T{tooth['FDI']} (det:{tooth['det_conf']:.2f})"
            
            # Add disease count to label if any
            if tooth['disease_count'] > 0:
                tooth_label += f" [{tooth['disease_count']} diseases]"
            
            # Draw label background for better visibility
            (label_width, label_height), _ = cv2.getTextSize(
                tooth_label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thickness
            )
            label_x = x
            label_y = max(label_height + 10, y - 10)
            
            # Draw background rectangle
            cv2.rectangle(image_array, 
                         (label_x, label_y - label_height - 5), 
                         (label_x + label_width + 10, label_y + 5), 
                         (0, 255, 0), -1)
            
            # Draw text in black for contrast
            cv2.putText(image_array, tooth_label, (label_x + 5, label_y - 5), 
                       cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0), font_thickness)
            
            # Draw diseases within this tooth
            for i, disease in enumerate(tooth['diseases']):
                x1, y1, x2, y2 = map(int, disease['bbox_xyxy'])
                disease_type = disease['disease_type']
                color = disease_colors.get(disease_type, (128, 128, 128))
                
                # Draw disease bounding box with medium thickness
                cv2.rectangle(image_array, (x1, y1), (x2, y2), color, max(1, line_thickness - 1))
                
                # Draw disease label with background
                disease_label = f"{disease_type}: {disease['confidence']:.2f}"
                (d_label_width, d_label_height), _ = cv2.getTextSize(
                    disease_label, cv2.FONT_HERSHEY_SIMPLEX, font_scale * 0.7, font_thickness
                )
                
                d_label_x = x1
                d_label_y = y1 + 20 + (i * 25)  # More spacing between labels
                
                # Draw background for disease label
                cv2.rectangle(image_array, 
                             (d_label_x, d_label_y - d_label_height - 3), 
                             (d_label_x + d_label_width + 6, d_label_y + 3), 
                             color, -1)
                
                # Draw disease text in white for contrast
                cv2.putText(image_array, disease_label, (d_label_x + 3, d_label_y - 3), 
                           cv2.FONT_HERSHEY_SIMPLEX, font_scale * 0.7, (255, 255, 255), font_thickness)
        
        # Draw unmatched diseases
        for disease in unmatched_diseases:
            x1, y1, x2, y2 = map(int, disease['bbox_xyxy'])
            disease_type = disease['disease_type']
            color = disease_colors.get(disease_type, (128, 128, 128))
            
            # Draw with dashed line style (approximated with multiple short lines)
            cv2.rectangle(image_array, (x1, y1), (x2, y2), color, line_thickness)
            
            # Draw unmatched label with background
            label = f"{disease_type} (unmatched): {disease['det_conf']:.2f}"
            (label_width, label_height), _ = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, font_scale * 0.8, font_thickness
            )
            
            label_x = x1
            label_y = max(label_height + 10, y1 - 10)
            
            # Draw background rectangle
            cv2.rectangle(image_array, 
                         (label_x, label_y - label_height - 5), 
                         (label_x + label_width + 10, label_y + 5), 
                         color, -1)
            
            # Draw text in white for contrast
            cv2.putText(image_array, label, (label_x + 5, label_y - 5), 
                       cv2.FONT_HERSHEY_SIMPLEX, font_scale * 0.8, (255, 255, 255), font_thickness)
        
        # Convert back to PIL Image
        result_image = Image.fromarray(cv2.cvtColor(image_array, cv2.COLOR_BGR2RGB))
        return result_image
        
    except Exception as e:
        print(f"Could not create visualization: {e}")
        import traceback
        traceback.print_exc()
        return None


def create_tooth_disease_chart(merged_teeth):
    """Create a chart showing diseases by tooth."""
    if not merged_teeth:
        return None
    
    # Prepare data
    data = []
    for tooth in merged_teeth:
        if tooth['disease_count'] > 0:
            for disease in tooth['diseases']:
                data.append({
                    'Tooth': f"FDI {tooth['FDI']}",
                    'Disease': disease['disease_type'],
                    'Confidence': disease['confidence'],
                    'IoU': disease.get('iou', 0),
                    'Containment': disease.get('containment', 0)
                })
    
    if not data:
        return None
    
    df = pd.DataFrame(data)
    
    # Create bar chart
    fig = px.bar(df, x='Tooth', y='Confidence', color='Disease',
                 title='Disease Confidence by Tooth',
                 hover_data=['IoU', 'Containment'])
    fig.update_layout(height=400)
    return fig


def create_disease_distribution_chart(summary):
    """Create a pie chart showing disease distribution."""
    if not summary.get('diseases_by_type'):
        return None
    
    diseases = list(summary['diseases_by_type'].keys())
    counts = list(summary['diseases_by_type'].values())
    
    fig = go.Figure(data=[go.Pie(labels=diseases, values=counts)])
    fig.update_layout(title_text='Disease Distribution', height=400)
    return fig


def create_confidence_distribution_chart(merged_teeth):
    """Create a histogram of confidence scores."""
    if not merged_teeth:
        return None
    
    tooth_confidences = [tooth['det_conf'] for tooth in merged_teeth]
    disease_confidences = []
    
    for tooth in merged_teeth:
        for disease in tooth['diseases']:
            disease_confidences.append(disease['confidence'])
    
    fig = go.Figure()
    
    if tooth_confidences:
        fig.add_trace(go.Histogram(x=tooth_confidences, name='Tooth Detection', opacity=0.7))
    
    if disease_confidences:
        fig.add_trace(go.Histogram(x=disease_confidences, name='Disease Detection', opacity=0.7))
    
    fig.update_layout(
        title='Confidence Score Distribution',
        xaxis_title='Confidence Score',
        yaxis_title='Count',
        height=400
    )
    
    return fig


def display_tooth_details(merged_teeth):
    """Display detailed information about each tooth."""
    if not merged_teeth:
        st.info("No teeth detected.")
        return
    
    st.subheader("🦷 Tooth Details")
    
    # Create tabs for each tooth
    if len(merged_teeth) <= 10:
        # Show all teeth in tabs if not too many
        tabs = st.tabs([f"Tooth {tooth['FDI']}" for tooth in merged_teeth])
        
        for tab, tooth in zip(tabs, merged_teeth):
            with tab:
                display_single_tooth(tooth)
    else:
        # Show in expandable sections if many teeth
        for tooth in merged_teeth:
            with st.expander(f"🦷 Tooth {tooth['FDI']} - {tooth['disease_count']} diseases"):
                display_single_tooth(tooth)


def display_single_tooth(tooth):
    """Display information for a single tooth."""
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Detection Confidence", f"{tooth['det_conf']:.3f}")
    
    with col2:
        st.metric("Classification Confidence", f"{tooth.get('cls_prob', 0):.3f}")
    
    with col3:
        st.metric("Diseases Found", tooth['disease_count'])
    
    # Display diseases
    if tooth['diseases']:
        st.write("**Diseases:**")
        for disease in tooth['diseases']:
            with st.container():
                st.markdown(f"""
                <div class="disease-item">
                    <strong>{disease['disease_type']}</strong><br>
                    Confidence: {disease['confidence']:.3f}<br>
                    IoU: {disease.get('iou', 0):.3f}<br>
                    Containment: {disease.get('containment', 0):.3f}
                </div>
                """, unsafe_allow_html=True)
    else:
        st.info("No diseases detected in this tooth.")


def main():
    """Main Streamlit app function."""
    
    # Header
    st.title("🦷 Dental Pipeline")
    st.markdown("""
    - **Detects and enumerates teeth** using FDI numbering
    - **Identifies dental diseases** (Cavities, Fillings, Impacted Teeth, Implants)
    - **Merges diseases with teeth** using IoU-based association
    """)
    
    # Sidebar for controls
    with st.sidebar:
        st.header("⚙️ Settings")
        
        # Confidence thresholds
        tooth_conf = st.slider(
            "Tooth Detection Confidence",
            min_value=0.1,
            max_value=0.9,
            value=0.25,
            step=0.05,
            help="Confidence threshold for tooth detection"
        )
        
        disease_conf = st.slider(
            "Disease Detection Confidence",
            min_value=0.1,
            max_value=0.9,
            value=0.25,
            step=0.05,
            help="Confidence threshold for disease detection"
        )
        
        st.divider()
        
        # Model status
        st.header("📦 Model Status")
        tooth_det_weights, tooth_cls_weights, disease_weights = load_models()
        
        if all([tooth_det_weights, tooth_cls_weights, disease_weights]):
            st.success("✅ All models loaded successfully")
        else:
            st.error("❌ Some models are missing")
            st.stop()
        
        st.divider()
    
    # Main content area    
    # File uploader
    uploaded_file = st.file_uploader(
        "Choose a dental X-ray image...",
        type=['png', 'jpg', 'jpeg', 'bmp', 'tiff'],
        help="Upload a dental X-ray image to analyze"
    )
    
    if uploaded_file is not None:
        # Display original image
        st.subheader("📷 Original Image")
        image = Image.open(uploaded_file)
        st.image(image, caption="Uploaded Image", width='stretch')
        
        # Process button
        if st.button("🔍 Analyze Image", type="primary"):
            with st.spinner("Processing image through complete pipeline..."):
                # Show some debug info
                st.info(f"📁 Processing file: {uploaded_file.name} ({uploaded_file.size} bytes)")
                
                # Try the main processing method first
                results = process_image_with_pipeline(
                    uploaded_file, tooth_det_weights, tooth_cls_weights, disease_weights,
                    tooth_conf, disease_conf
                )
                
                # If that fails, try alternative method
                if results is None:
                    st.warning("⚠️ Primary method failed, trying alternative approach...")
                    results = process_image_alternative(
                        uploaded_file, tooth_det_weights, tooth_cls_weights, disease_weights,
                        tooth_conf, disease_conf
                    )
            
            if results is not None:
                # Store results in session state
                st.session_state['results'] = results
                st.success("✅ Analysis completed successfully!")
            else:
                st.error("❌ Analysis failed. Please try again.")
                st.info("💡 **Troubleshooting tips:**")
                st.markdown("""
                - Make sure the image file is not corrupted
                - Try with a different image format (PNG, JPG)
                - Check that all model files are present
                - Try adjusting the confidence thresholds
                - Try the "Test with Sample Image" button first
                """)
    
    # Display results if available
    if 'results' in st.session_state:
        results = st.session_state['results']
        merged_teeth = results['merged_teeth']
        unmatched_diseases = results['unmatched_diseases']
        summary = results['summary']
        
        st.header("📊 Analysis Results")
        
        # Summary metrics
        col1, col2, col3, col4, col5 = st.columns(5)
        
        with col1:
            st.metric("Total Teeth", summary['total_teeth'])
        
        with col2:
            st.metric("Teeth with Diseases", summary['teeth_with_diseases'])
        
        with col3:
            st.metric("Total Diseases", summary['total_diseases'])
        
        with col4:
            st.metric("Matched Diseases", summary['matched_diseases'])
        
        with col5:
            st.metric("Unmatched Diseases", summary['unmatched_diseases'])
        
        # Visualization
        st.subheader("🎨 Visualization")
        
        # Load and display the generated visualization
        vis_path = results['visualization_path']
        vis_image = None
        
        # Try to load from file first
        if vis_path and vis_path.exists():
            try:
                vis_image = Image.open(vis_path)
                st.image(vis_image, caption="Analysis Results", 
                        width='stretch')
            except Exception as e:
                st.warning(f"Could not load visualization image: {e}")
                vis_image = None
        
        # If file loading failed, create visualization from results data
        if vis_image is None:
            st.info("Creating high-quality visualization from results data...")
            vis_image = create_visualization_from_results(uploaded_file, merged_teeth, unmatched_diseases)
            
            if vis_image is not None:
                st.image(vis_image, caption="High-Quality Analysis Results", 
                        width='stretch')
                
                # Add option to download the high-quality visualization
                st.info("💡 **Result Visualization**")
            else:
                st.warning("Could not create visualization. The analysis completed successfully, but visualization could not be generated.")
        
        # Charts and analysis
        st.subheader("📈 Analysis Charts")
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Disease distribution pie chart
            disease_chart = create_disease_distribution_chart(summary)
            if disease_chart:
                st.plotly_chart(disease_chart, width='stretch')
            else:
                st.info("No diseases detected for chart.")
        
        with col2:
            # Confidence distribution
            conf_chart = create_confidence_distribution_chart(merged_teeth)
            if conf_chart:
                st.plotly_chart(conf_chart, width='stretch')
            else:
                st.info("No data for confidence chart.")
        
        # Tooth-disease relationship chart
        tooth_disease_chart = create_tooth_disease_chart(merged_teeth)
        if tooth_disease_chart:
            st.plotly_chart(tooth_disease_chart, width='stretch')
        
        # Detailed tooth information
        display_tooth_details(merged_teeth)
        
        # Unmatched diseases
        if unmatched_diseases:
            st.subheader("⚠️ Unmatched Diseases")
            st.warning(f"Found {len(unmatched_diseases)} diseases that couldn't be associated with any tooth.")
            
            for disease in unmatched_diseases:
                st.write(f"- **{disease['disease_type']}**: Confidence {disease['det_conf']:.3f}")
        
        # Download results
        st.subheader("💾 Download Results")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            if st.button("📄 Download JSON"):
                json_data = json.dumps(results, indent=2, default=str)
                st.download_button(
                    label="Download JSON Results",
                    data=json_data,
                    file_name="dental_analysis_results.json",
                    mime="application/json"
                )
        
        with col2:
            if st.button("📊 Download CSV"):
                # Create CSV data
                csv_data = []
                for tooth in merged_teeth:
                    if tooth['disease_count'] > 0:
                        for disease in tooth['diseases']:
                            csv_data.append({
                                'Tooth_FDI': tooth['FDI'],
                                'Tooth_Confidence': tooth['det_conf'],
                                'Disease_Type': disease['disease_type'],
                                'Disease_Confidence': disease['confidence'],
                                'IoU': disease.get('iou', 0),
                                'Containment': disease.get('containment', 0)
                            })
                
                if csv_data:
                    df = pd.DataFrame(csv_data)
                    csv_string = df.to_csv(index=False)
                    st.download_button(
                        label="Download CSV Results",
                        data=csv_string,
                        file_name="dental_analysis_results.csv",
                        mime="text/csv"
                    )
                else:
                    st.info("No data to export to CSV.")
        
        with col3:
            if vis_path.exists():
                with open(vis_path, "rb") as file:
                    st.download_button(
                        label="🖼️ Download Visualization",
                        data=file.read(),
                        file_name="dental_analysis_visualization.jpg",
                        mime="image/jpeg"
                    )
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: #666;'>
        <small>Detects teeth, enumerates with FDI numbers, and associates diseases</small>
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()

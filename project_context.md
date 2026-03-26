Project Context: "Hot Heel" Detection Streamlit App (Phase 1)
1. Project Overview
1.1 Purpose
The goal of this project is to build a web-based user interface for a machine learning tool that detects a specific object called a "Hot Heel" and estimates its depth. Users will upload media (images or video), configure detection and depth models, and view the final annotated results.
1.2 Target User
Machine Learning engineers and domain experts who need a streamlined, dashboard-style interface to test different ML model combinations for Hot Heel analysis.
1.3 Scope of Phase 1
This phase is strictly limited to Frontend/UI implementation using Streamlit.
* There will be no actual backend ML logic, model loading, or real inference.
* All data, images, and results must be static placeholders.
* The primary goal is to establish the layout, component structure, and state management flow outlined in the provided UI sketch.
2. Technology Stack
* Framework: Python / Streamlit
* Layout/Styling: Native Streamlit layout components (st.columns, st.container) and standard Markdown.
3. Architecture & State Management
Since Streamlit runs top-to-bottom on every interaction, the AI IDE must implement Session State (st.session_state) to manage the three distinct "screens" of the application flow:
* upload_screen: The initial media selection view.
* config_screen: The model configuration view (acting as the dialog box from the sketch).
* results_screen: The final output view.
The app should use callback functions attached to buttons to update the st.session_state.current_screen variable, forcing Streamlit to render only the relevant UI section.
4. Detailed UI Component Requirements
Based on the hand-drawn wireframe, the application must be built with the following three views:
4.1. Screen 1: Media Selection (Initial View)
Layout: A two-column grid using st.columns(2). Both columns should be wrapped in bordered containers to match the boxed aesthetic of the sketch.
* Left Column (Upload):
   * Heading: "Image / Video"
   * Component: A Streamlit file uploader (st.file_uploader) accepting .jpg, .png, and .mp4 formats.
   * Interaction: Upon a successful file upload, a button should appear allowing the user to proceed to the Configuration screen.
* Right Column (Camera):
   * Heading: "Camera"
   * Component: A Streamlit camera input (st.camera_input).
   * Interaction: Upon capturing an image, a button should appear allowing the user to proceed to the Configuration screen.
4.2. Screen 2: Configuration "Dialog" (Setup View)
Layout: This view should be wrapped in an st.form to ensure slider adjustments don't trigger constant app reruns. The layout within the form is a two-column split.
* Left Column (Controls):
   * Detection: A segmented control or horizontal radio button (st.radio) with options: "Yolo." and "RF-DETR".
   * MDE (Monocular Depth Estimation): A segmented control or horizontal radio button with options: "DA2", "DA3", and "ZOE".
   * Confidence: A slider (st.slider) ranging from 0 to 100%.
   * Submit: A form submit button (st.form_submit_button). Clicking this must change the session state to transition the app to the Results Screen.
* Right Column (Media & Video Controls):
   * Media Preview: A visually distinct placeholder box (using st.info or an empty container) indicating where the uploaded image/video will be previewed.
   * Video Snippet: A dual-thumb range slider. In Streamlit, this is an st.slider passed a tuple (e.g., value=(10, 25)). It should represent the start and end time for video inference processing.
4.3. Screen 3: Results Display (Final View)
Layout: A two-column layout where the left column is narrower (for text) and the right column is wider (for media).
* Left Column (Results Summary):
   * Heading: "Results Summary" (styled with Markdown to include an underline).
   * Content: Use Markdown or st.metric to display the following static placeholder text exactly as written:
     * Model (Combo): [e.g., Yolo / DA3]
     * Conf. Score: [e.g., 95%]
     * Depth of Hot Heel: [e.g., 2.3 units]
* Right Column (Annotated Output):
   * Component: A large, bordered container acting as a placeholder.
   * Content: Display a static, placeholder image that simulates a bounding box annotation, accompanied by text confirming this is the "Annotated Video/Image Snippet".
5. Implementation Rules for the AI IDE
* No ML Libraries: Do not import torch, cv2, ultralytics, or any ML-specific libraries. Stick strictly to streamlit and standard Python libraries for Phase 1.
* Clean Transitions: Ensure transitions between the three states feel logical and don't strand the user. Include a "Start Over" button on the final results page to clear the session state and return to Screen 1.
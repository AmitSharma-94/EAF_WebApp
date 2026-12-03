# **Revised Abstract** 

Reliable monitoring of the hot heel in electric arc furnace steelmaking is important for assessing furnace condition, process stability, and operational efficiency. However, direct observation and quantitative assessment are challenging due to high temperatures, intense thermal radiation, dust, smoke, slag coverage, occlusions, and restricted optical access. This work presents a computer-vision-based pipeline for automatic hot-heel localization and apparent depth estimation from image and video data. A YOLO-based detector, fine-tuned for 100 epochs on annotated furnace images, is used to identify candidate hot-heel regions. When multiple candidates are detected, the bounding box closest to the furnace reference center is selected for subsequent analysis. The selected region is processed using monocular depth-estimation models, including Depth Anything V2, Depth Anything V3, and ZoeDepth. The resulting model-predicted depth maps are upsampled to the original image resolution and evaluated at the detected hot-heel region. Center-point depth values are complemented by region-based statistics and a spatial consistency score derived from the coefficient of variation within the detected region. The pipeline generates annotated images, processed video outputs, depth-distribution histograms, and depth-over-time curves. The proposed approach demonstrates the feasibility of combining object detection and monocular depth estimation for AI-assisted visual monitoring of EAF operation. The results provide a basis for automated hot-heel observation and future integration into industrial decision-support systems, while highlighting the need for plant-specific calibration to obtain physically validated absolute depth measurements. 

# **1. Introduction** 

# **1.1 Background: Electric Arc Furnace Steelmaking** 

Suggested citation-enhanced text: 

Electric arc furnace steelmaking is a key production route for scrap-based steelmaking and is increasingly important in the context of resource efficiency, flexible steel production, and reduction of direct CO<sup>❑</sup> 2 emissions compared with conventional integrated blast furnace routes [1–3]. In EAF operation, the hot heel, i.e., the retained molten metal after tapping, contributes to thermal stability, faster scrap melting, improved arc stability, and smoother process operation [1,2]. Hot-heel practice can also influence energy efficiency, refractory wear, slag-metal interaction, and the stability of subsequent charging and melting phases [2– 4]. 

# Suggested references here: 

- Fruehan / _The Making, Shaping and Treating of Steel_ [1] 

- Toulouevski and Zinurov [2] 

- Hay et al. EAF process model review [3] 

- Pretorius and Carlisle foamy slag fundamentals [4] 

# Add clarification: 

In the present work, the term hot heel refers to the visually observable high-temperature molten-metal region visible in furnace images. The proposed method does not directly measure the total retained liquid-steel mass or true bath depth. Instead, it estimates imagebased descriptors and model-predicted apparent depth values associated with the visible hot-heel surface. 

# **1.2 Motivation** 

# Suggested citation-enhanced text: 

Direct visual monitoring of the EAF interior is difficult because of intense thermal radiation, smoke, dust, slag coverage, electrode obstruction, high dynamic range, camera contamination, and changing viewing geometry. Conventional EAF monitoring relies strongly on electrical, chemical, thermal, acoustic, and off-gas-related process information [2,3]. While these signals are essential for process control, they do not always provide direct spatial information about the visible furnace bath or hot-heel region. Computer vision and deep learning offer the potential to extract reproducible visual indicators from image data and have already shown strong performance in industrial inspection and automated feature extraction tasks [5,6]. 

# Suggested references here: 

- EAF monitoring and models: [2,3] 

- General computer vision/industrial inspection: [5,6] 

# **1.3 Research Gap** 

Suggested citation-enhanced text: 

Deep learning-based object detection has become a standard approach for real-time localization tasks, with YOLO-type architectures being particularly relevant because of their favorable trade-off between speed and accuracy [7]. In parallel, monocular depth estimation has advanced substantially through dense prediction transformers, MiDaS, ZoeDepth, and Depth Anything models [8–12]. However, the physical reliability of monocular depth estimation in harsh metallurgical environments remains insufficiently investigated. EAF images differ strongly from natural-scene datasets because of saturation, thermal radiation, smoke, slag, low-texture molten surfaces, and non-standard camera viewpoints. Therefore, the combination of hot-heel localization, apparent depth estimation, spatial consistency analysis, and time-resolved visualization represents a relevant but underexplored research direction. 

Suggested references here: 

- YOLO: [7] 

- MiDaS/DPT/ZoeDepth/Depth Anything: [8–12] 

# **1.4 Objectives and Contributions** 

Suggested contribution statement: 

This work contributes: 

1. A complete image/video processing pipeline for AI-assisted hot-heel monitoring in EAF operation. 

2. A YOLO-based detection module fine-tuned for visible hot-heel localization, building on real-time object detection principles [7]. 

3. A comparative analysis of monocular depth-estimation models, including Depth Anything V2, ZoeDepth, and an additional locally implemented Depth Anything V3 model, for furnace-image analysis [10–12]. 

4. A depth-sampling and aggregation strategy using center-point values, ROI statistics, and spatial consistency scoring. 

5. Visualization outputs including annotated frames, depth-distribution histograms, and depth-over-time curves for process interpretation. 

6. A discussion of the limitations of uncalibrated monocular depth estimation in EAF environments. 

Important correction: 

If Depth Anything V3 does not have an official paper or stable repository citation, do not cite it as a peer-reviewed method. Instead, describe it as a locally implemented experimental model and provide repository/version information in the Methods or Supplementary Information. 

# **2. Related Work** 

# **2.1 Process Monitoring in Electric Arc Furnace Steelmaking** 

Suggested citation-enhanced text: 

EAF process monitoring has traditionally relied on electrical measurements, energy input, arc behavior, chemical analysis, off-gas information, thermal signals, and empirical or mathematical process models [2,3]. Mathematical modeling has been widely used to describe energy transfer, melting behavior, slag-metal reactions, and process dynamics in EAF steelmaking [3]. Foamy slag behavior is also a central monitoring and control topic because it affects arc stability, energy transfer, refractory wear, and furnace efficiency [4]. 

Relevant citations: 

- EAF fundamentals: [1,2] 

- EAF mathematical process models: [3] 

- Foamy slag: [4] 

# **2.2 Computer Vision in Metallurgical and Industrial Processes** 

Suggested citation-enhanced text: 

Computer vision has become an important tool for automated industrial monitoring, quality inspection, and feature extraction. Deep convolutional networks have been successfully applied in industrial inspection because they can learn task-specific features directly from image data [6]. However, metallurgical environments impose additional challenges, including high dynamic range, smoke, dust, thermal radiation, moving equipment, scarce annotated datasets, and strong domain shifts between plants and operating states. These challenges motivate task-specific training, robust validation, and careful interpretation of model outputs. 

Relevant citations: 

- Industrial visual inspection and CNNs: [6] 

- General computer vision reference: [5] 

# **2.3 Object Detection for Industrial Monitoring** 

Suggested citation-enhanced text: 

YOLO introduced a single-stage object-detection framework that performs object localization and classification in a unified real-time network [7]. Such architectures are attractive for industrial monitoring because they can process images or video streams with low latency. For hot-heel monitoring, YOLO-style detection provides a practical way to localize visible molten regions before applying downstream depth-estimation or visualization modules. Standard object-detection metrics such as intersection over union, precision, recall, and mean average precision are commonly used in benchmark datasets such as PASCAL VOC and COCO [13,14]. 

Relevant citations: 

- YOLO: [7] 

- PASCAL VOC metrics: [13] 

- COCO metrics: [14] 

# **2.4 Monocular Depth Estimation** 

Suggested citation-enhanced text: 

Monocular depth estimation aims to infer dense depth information from a single RGB image. MiDaS demonstrated robust zero-shot monocular depth estimation by mixing multiple training datasets [8]. Dense Prediction Transformers introduced transformer-based architectures for dense prediction tasks, including depth estimation [9]. ZoeDepth combined relative and metric depth estimation to improve zero-shot transfer to metric depth prediction [10]. More recently, Depth Anything and Depth Anything V2 have used large-scale data and foundation-model-inspired training strategies to improve generalization in 

monocular depth estimation [11,12]. Despite these advances, applying such models to EAF scenes is challenging because furnace images contain intense radiation, saturated regions, smoke, slag, and visual structures that differ strongly from the natural-scene data used to train most depth models. 

Relevant citations: 

- MiDaS: [8] 

- DPT: [9] 

- ZoeDepth: [10] 

- Depth Anything: [11] 

- Depth Anything V2: [12] 

Important note for your paper: 

The model outputs should be described as **model-predicted apparent depth estimates** unless validated against calibrated plant measurements. Without calibration, they should not be interpreted as direct physical measurements of the real hot-heel bath depth. 

# **2.5 Research Gap Summary** 

Suggested citation-enhanced text: 

Existing literature demonstrates the relevance of EAF process modeling and monitoring [2,3], the potential of deep learning for industrial visual inspection [6], and the rapid progress of object detection and monocular depth estimation [7–12]. However, the combination of visible hot-heel localization, monocular apparent depth estimation, spatial consistency assessment, and time-resolved video visualization has not been sufficiently investigated for EAF operation. The present work addresses this gap by proposing and evaluating a modular deep-learning pipeline for AI-assisted hot-heel monitoring. 

# **3. Methodology** 

# **3.1 Overview of the Proposed Pipeline** 

Suggested caption with citations: 

**Figure 2.** Proposed computer-vision pipeline for hot-heel monitoring in electric arc furnace operation. The pipeline accepts image batches or video streams, detects visible hot-heel candidates using a YOLO-based detector [7], selects the candidate closest to the furnace reference position, estimates model-predicted apparent depth using selected monocular depth-estimation models [8–12], and generates annotated outputs, depth histograms, and temporal depth curves. 

Correct the workflow labels: 

- “furnance” → “furnace” 

- “Conf threshold” → “confidence threshold” 

- “Metric Depth Estimation” → “Monocular Apparent Depth Estimation” 

- “Metric depth map” → “model-predicted depth map” 

- “Score = 1 − min CV 1” → _S_ =1- _min ⁡_ ( _CV ,_ 1) 

# **3.2 Data Acquisition** 

Suggested citation-free, because this is your own experimental setup. 

Add: 

To avoid temporal data leakage, training, validation, and test sets should preferably be separated by video sequence, heat, tapping cycle, or recording campaign rather than by random frame-level splitting. Consecutive video frames are highly correlated, and random frame-level splitting can overestimate model generalization. 

Suggested Table 2: 

|**Parameter**|**Value**|
|---|---|
|Process|Electric arc furnace steelmaking|
|Data type|RGB images/videos, thermal images if applicable|
|Number of images|_N img_|
|Number of videos|_N vid_|
|Number of heats/campaigns|_N heat_|
|Video frame rate|_f video_|
|Sampling rate used|_f sample_|
|Image resoluton|_W × H_|
|Number of annotated hot-heel instances|_N boxes_|
|Number of negatve frames|_N_neg|
|Train/validaton/test split|heat-wise or video-wise preferred|
|Camera positon|roof/side/inspecton port/control-room view|
|Major disturbances|smoke, dust, saturaton, slag, electrode occlusion|
|Calibraton informaton|available/not available|



# **3.3 Hot-Heel Annotation and Labeling** 

Suggested text: 

The visible hot-heel region was annotated using rectangular bounding boxes around the visually identifiable high-temperature molten-metal region. Frames with severe occlusion, complete saturation, or no visible hot heel were labeled as negative or uncertain samples, depending on the annotation protocol. In frames with multiple hot-heel-like regions, all visible candidates were annotated, while the inference pipeline subsequently selected the candidate closest to the predefined furnace reference center. 

No external citation is required unless you use a specific annotation tool or annotation protocol. 

# **3.4 Hot-Heel Detection Model** 

Suggested citation-enhanced text: 

A YOLO-based object detector was selected because YOLO formulates detection as a singlestage regression problem and is suitable for real-time image and video processing [7]. The model was initialized from pretrained weights and fine-tuned for 100 epochs on the annotated hot-heel dataset. Predictions were filtered using a confidence threshold and nonmaximum suppression. 

If you use a specific YOLO implementation, cite it properly: 

- YOLOv1 theoretical foundation: [7] 

- YOLOv4 if used: [15] 

- Ultralytics YOLOv5/YOLOv8/YOLO11: cite the official software repository or Zenodo record if applicable. 

Suggested Table 3: 

|**Parameter**|**Value**|
|---|---|
|Detector|YOLO, specify version|
|Pretraining|COCO/ImageNet/custom|
|Epochs|100|
|Input size|_H_in_×W_in|
|Batch size|...|
|Optmizer|...|
|Inital learning rate|...|
|Confdence threshold|...|
|NMS IoU threshold|...|
|Augmentatons|brightness, contrast, blur, scaling, cropping, rotaton if applicable|



# **Parameter** 

# **Value** 

Split strategy heat-wise/video-wise/frame-wise 

GPU/CPU ... 

... Average inference time 

# **3.5 Candidate Selection Strategy** 

No external citation required; this is your own method. 

Use: 



Optional improved rule: 



where _si_ is the detector confidence and _α ∈_ [ 0,1 ]. 

# **3.6 Image Preprocessing** 

Suggested citation-enhanced text: 

Frames were decoded using OpenCV [16], converted from BGR to RGB when required, resized to the model-specific input resolution, normalized using model-specific mean and standard deviation values, and converted into float32 tensors. Neural-network inference was performed using PyTorch [17] and, where applicable, the Hugging Face Transformers library [18]. 

Relevant citations: 

- OpenCV: [16] 

- PyTorch: [17] 

- Hugging Face Transformers: [18] 

# **3.7 Monocular Apparent Depth Estimation Models** 

# **3.7.1 Depth Anything V2** 

Suggested text: 

Depth Anything V2 was included as a recent monocular depth-estimation model designed for improved generalization [12]. Depending on the checkpoint used, the output may 

correspond to relative depth or metric-like depth. Therefore, the exact checkpoint, model variant, and inference settings should be reported. 

# **3.7.2 Depth Anything V3** 

Important correction: 

I cannot verify a genuine peer-reviewed or official citable publication for Depth Anything V3 from my available knowledge. If this model is central to the paper, you should provide the exact repository, checkpoint, release date, license, and citation. Until then, it should be described as a locally implemented experimental depth model rather than cited as a standard peer-reviewed method. 

# Recommended wording: 

A locally implemented Depth Anything V3 model was additionally evaluated as an experimental depth-estimation model. The exact source repository, checkpoint, version, and citation should be reported to ensure reproducibility. 

# **3.7.3 ZoeDepth** 

Suggested text: 

ZoeDepth was included as a monocular metric-depth baseline because it combines relative depth estimation with metric depth transfer [10]. Its architecture builds on the broader development of robust monocular depth estimation, including MiDaS and DPT-based dense prediction models [8,9]. 

# **Suggested Table 4** 

|**Model**|**Backbone/Encoder**|**Output**<br>**Interpretaton**|**Implementaton**|**Citaton**|
|---|---|---|---|---|
|Depth<br>Anything V2|ViT/DPT-based,<br>depending on<br>checkpoint|relatve or metric-<br>like, depending on<br>checkpoint|Hugging Face<br>Transformers/local<br>implementaton|[12]|
|Depth<br>Anything V3|specify exact source|model-predicted<br>depth|local source API|citaton to<br>be<br>verifed|
|ZoeDepth|MiDaS/DPT-related<br>backbone + metric<br>binning|metric predicton,<br>uncalibrated for<br>EAF|torch.hub|[10]|
|MiDaS/DPT<br>background|DPT/transformer dense<br>predicton|<br>relatve depth|literature background|[8,9]|



# **3.8 Depth Sampling and Spatial Consistency** 

No external citation is necessary for your own consistency metric, but define it clearly. For each selected model _m_ , with depth map _Dm_ , the center depth is: 



The ROI mean depth is: 



The ROI standard deviation is: 

The ROI median depth is: 



The coefficient of variation is: 



The spatial consistency score is: 



with: 



For multiple selected models: 



Inter-model spread: 



ROI-based minimum and maximum: 



Important interpretation: 

These descriptors are used as model-predicted apparent depth indicators. Without calibration, they should not be interpreted as direct measurements of true hot-heel bath depth or retained molten-steel volume. 

# **3.9 Output Generation and Visualization** 

Suggested citation-enhanced text: 

Annotated images and videos were generated using OpenCV [16]. Interactive depth histograms and temporal depth curves were generated for analysis and dashboard visualization. For journal submission, all interactive plots should be exported as static highresolution figures according to Wiley figure requirements. 

If you use Plotly and want to cite it, cite software documentation or the software package, but this is often not essential unless it is central to the method. 

# **3.10 Evaluation Metrics** 

Suggested citation-enhanced text: 

Object-detection performance was evaluated using precision, recall, F1-score, intersection over union, and mean average precision. These metrics are widely used in object-detection benchmarks such as PASCAL VOC and COCO [13,14]. 

Use: 



If reference depth is available: 



If no reference depth is available, avoid using the word **accuracy** . Use: 

- inter-model agreement, 

- ROI spatial consistency, 

- temporal smoothness, 

- qualitative plausibility, 

- correlation with known process events, 

- comparison with operator observations. 

# **4. Results and Discussion** 

# **4.1 Detection Performance** 

Suggested citation-enhanced discussion: 

The YOLO-based detector was evaluated using standard object-detection metrics [7,13,14]. Since EAF scenes are strongly affected by visibility conditions, performance should be reported not only as an overall score but also under different image-quality categories, such as clear visibility, smoke/dust, slag coverage, saturation, glare, and electrode occlusion. 

Suggested Table 6: 

**Test condition Precision Recall F1-score** **<u>mAP@0.5 mAP@0.5:0.95 Number of frames</u>** 

|Clear visibility<br>...|...|...|...|...|...|
|---|---|---|---|---|---|
|Smoke/dust<br>...|...|...|...|...|...|
|Slag-covered<br>...|...|...|...|...|...|
|Saturated/glare ...|...|...|...|...|...|
|Overall<br>...|...|...|...|...|...|



# **4.2 Apparent Depth Estimation and Inter-Model Comparison** 

Suggested text: 

The depth-estimation stage was evaluated by comparing the model-predicted apparent depth values from Depth Anything V2, ZoeDepth, and the locally implemented Depth Anything V3 model. Since monocular depth estimation is inherently ill-posed and the furnace domain differs substantially from standard training datasets, the analysis focuses on consistency, temporal stability, and qualitative plausibility unless reference depth measurements are available [8–12]. 

Suggested Table 7: 

|**Model**|**Center**<br>**depth / m**|**ROI**<br>**mean /**<br>**m**|**ROI**<br>**median /**<br>**m**|**ROI**<br>**consistency**<br>**score**|**Runtme /**<br>**frame**|**Remarks**|
|---|---|---|---|---|---|---|
|Depth|||||||
|Anything V2|<sup>...</sup>|...|...|...|...|...|
|Depth||||||citaton/source|
|Anything V3|<sup>...</sup>|...|...|...|...|required|
|ZoeDepth|...|...|...|...|...|...|



# **4.3 Spatial Consistency of Hot-Heel Depth** 

Suggested text: 

A high spatial consistency score indicates that the predicted depth values within the detected hot-heel region are relatively homogeneous. Such cases may correspond to clearly visible molten-metal regions or stable model predictions. Low consistency scores may arise from slag coverage, smoke, overexposure, partial occlusion, or actual surface irregularity. 

Therefore, the score is interpreted as a depth-map reliability indicator rather than a direct physical measure of hot-heel uniformity. 

No additional external citation required. 

# **4.4 Depth Distribution for Image Batches** 

Suggested text: 

Depth-distribution histograms allow comparison of the apparent depth ranges predicted by the different models. Outliers should be inspected visually to determine whether they originate from actual process variation, detection errors, model failures, or degraded image quality. 

No additional citation required. 

# **4.5 Temporal Depth Monitoring in Videos** 

Suggested text: 

The temporal depth curves transform video data into time-resolved visual process indicators. Sudden deviations in model-predicted depth may indicate visibility loss, slag movement, scrap displacement, camera motion, changing illumination, electrode obstruction, or actual changes in the visible hot-heel surface. These curves should therefore be interpreted together with annotated frames and available process signals such as power input, oxygen injection, carbon injection, charging, tapping, or furnace tilting events [2,3]. 

Relevant citations: 

- EAF process operation and monitoring: [2,3] 

# **4.6 Practical Relevance for EAF Operation** 

Suggested text: 

The proposed system may support retrospective heat analysis, operator assistance, visual event logging, and development of data-driven process indicators. However, it should currently be understood as a decision-support and visual monitoring approach rather than a direct closed-loop control system. This distinction is important because absolute physical interpretation of monocular depth predictions requires calibration and validation. 

Relevant citations: 

- EAF process modeling/monitoring background: [3] 

- Depth model limitations: [8–12] 

# **4.7 Limitations** 

Suggested citation-enhanced limitation paragraph: 

The main limitation is the physical interpretation of monocular depth estimates. Monocular depth estimation has progressed substantially in recent years [8–12], but its application to 

EAF images remains challenging because of domain shift, saturation, thermal radiation, smoke, slag, and restricted viewing geometry. Without camera calibration, known furnace geometry, stereo reference data, laser measurements, or another independent reference, the predicted depth values cannot be interpreted as direct measurements of true hot-heel bath depth. 

# **5. Conclusion** 

Suggested revised conclusion: 

This study presented a deep-learning-based pipeline for AI-assisted hot-heel localization and apparent depth estimation in electric arc furnace steelmaking. The proposed method combines a YOLO-based detector [7] with multiple monocular depth-estimation models, including ZoeDepth and Depth Anything V2 [10,12]. By selecting the detected hot-heel candidate closest to the furnace reference center and extracting center-point and ROI-based depth descriptors, the system converts image and video data into interpretable visual process indicators. The generated annotated frames, depth-distribution histograms, and temporal depth curves provide useful outputs for process observation, retrospective heat analysis, and potential operator-support applications. 

The results are expected to demonstrate the feasibility of combining object detection and monocular depth estimation for furnace-image analysis. However, the absolute physical interpretation of the predicted depth values remains limited without plant-specific calibration or independent reference measurements. Therefore, the proposed method should currently be understood as a visual monitoring and decision-support approach rather than a direct measurement system for hot-heel bath depth or retained liquid-steel volume. Future work should focus on calibration with known furnace geometry, comparison with stereo or laser-based measurements, segmentation-based hot-heel representation, uncertainty estimation, multimodal integration with thermal and process data, and real-time industrial deployment. 

# **Reference List** 

Below is a cleaned reference list in a Wiley-compatible numbered style. Please still verify formatting against the final **Steel Research International** author guidelines. 

# **EAF and Steelmaking References** 

**[1]** R. J. Fruehan, Ed., _The Making, Shaping and Treating of Steel: Steelmaking and Refining Volume_ , 11th ed., AISE Steel Foundation, Pittsburgh, PA, USA, 1998. 

**[2]** Y. N. Toulouevski, I. Y. Zinurov, _Innovation in Electric Arc Furnaces: Scientific Basis for Selection_ , Springer, Berlin, Germany, 2010. 

**[3]** T. Hay, V.-V. Visuri, T. Echterhof, M. Aula, “A Review of Mathematical Process Models for the Electric Arc Furnace Process,” _Steel Research International_ **2021** , _92_ , 2000395. DOI: 10.1002/srin.202000395 

**[4]** E. B. Pretorius, R. C. Carlisle, “Foamy Slag Fundamentals and Their Practical Application to Electric Furnace Steelmaking,” in _Proceedings of the Electric Furnace Conference_ , Iron & Steel Society, 1998. 

Note: Reference [4] is a genuine and widely cited EAF foamy-slag reference, but you should verify exact proceedings volume and page numbers before final submission. 

# **Computer Vision and Deep Learning References** 

**[5]** R. Szeliski, _Computer Vision: Algorithms and Applications_ , 2nd ed., Springer, Cham, Switzerland, 2022. 

**[6]** D. Weimer, B. Scholz-Reiter, M. Shpitalni, “Design of Deep Convolutional Neural Network Architectures for Automated Feature Extraction in Industrial Inspection,” _CIRP Annals_ **2016** , _65_ , 417–420. 

DOI: 10.1016/j.cirp.2016.04.072 

**[7]** J. Redmon, S. Divvala, R. Girshick, A. Farhadi, “You Only Look Once: Unified, Real-Time Object Detection,” in _Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition_ , Las Vegas, NV, USA, 2016, pp. 779–788. DOI: 10.1109/CVPR.2016.91 

**[8]** R. Ranftl, K. Lasinger, D. Hafner, K. Schindler, V. Koltun, “Towards Robust Monocular Depth Estimation: Mixing Datasets for Zero-Shot Cross-Dataset Transfer,” _IEEE Transactions on Pattern Analysis and Machine Intelligence_ **2022** , _44_ , 1623–1637. DOI: 10.1109/TPAMI.2020.3019967 

**[9]** R. Ranftl, A. Bochkovskiy, V. Koltun, “Vision Transformers for Dense Prediction,” in _Proceedings of the IEEE/CVF International Conference on Computer Vision_ , 2021, pp. 12179– 12188. 

DOI: 10.1109/ICCV48922.2021.01196 

**[10]** S. F. Bhat, R. Birkl, D. Wofk, P. Wonka, M. Müller, “ZoeDepth: Zero-Shot Transfer by **2023** . Combining Relative and Metric Depth,” arXiv preprint arXiv: 2302.12288 

**[11]** L. Yang, B. Kang, Z. Huang, Z. Zhao, X. Xu, J. Feng, H. Zhao, “Depth Anything: Unleashing the Power of Large-Scale Unlabeled Data,” in _Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition_ , 2024. arXiv: 2401.10891 

**[12]** L. Yang, B. Kang, Z. Huang, X. Xu, J. Feng, H. Zhao, “Depth Anything V2,” arXiv preprint **2024** . 

arXiv: 2406.09414 

# **Object-Detection Metrics and Benchmarks** 

**[13]** M. Everingham, S. M. A. Eslami, L. Van Gool, C. K. I. Williams, J. Winn, A. Zisserman, “The Pascal Visual Object Classes Challenge: A Retrospective,” _International Journal of Computer Vision_ **2015** , _111_ , 98–136. 

DOI: 10.1007/s11263-014-0733-5 

**[14]** T.-Y. Lin, M. Maire, S. Belongie, J. Hays, P. Perona, D. Ramanan, P. Dollár, C. L. Zitnick, “Microsoft COCO: Common Objects in Context,” in _Computer Vision – ECCV 2014_ , Springer, Cham, Switzerland, 2014, pp. 740–755. DOI: 10.1007/978-3-319-10602-1_48 

**[15]** A. Bochkovskiy, C.-Y. Wang, H.-Y. M. Liao, “YOLOv4: Optimal Speed and Accuracy of **2020** . Object Detection,” arXiv preprint arXiv: 2004.10934 

Use [15] only if you discuss YOLOv4 or YOLO evolution. If your model is YOLOv8, YOLOv9, YOLOv10, or YOLO11, cite the exact implementation/paper instead. 

# **Software and Implementation References** 

**[16]** G. Bradski, “The OpenCV Library,” _Dr. Dobb’s Journal of Software Tools_ **2000** . 

**[17]** A. Paszke, S. Gross, F. Massa, A. Lerer, J. Bradbury, G. Chanan, T. Killeen, Z. Lin, N. Gimelshein, L. Antiga, et al., “PyTorch: An Imperative Style, High-Performance Deep Learning Library,” in _Advances in Neural Information Processing Systems_ , 2019, _32_ . 

**[18]** T. Wolf, L. Debut, V. Sanh, J. Chaumond, C. Delangue, A. Moi, P. Cistac, T. Rault, R. Louf, M. Funtowicz, et al., “Transformers: State-of-the-Art Natural Language Processing,” in _Proceedings of the 2020 Conference on Empirical Methods in Natural Language Processing: System Demonstrations_ , 2020, pp. 38–45. 

DOI: 10.18653/v1/2020.emnlp-demos.6 

Optional, only if you explicitly mention Plotly: 

**[19]** Plotly Technologies Inc., _Collaborative Data Science_ , Montréal, QC, Canada, 2015. Available: https://plot.ly 

# **Citation Cross-Check Status** 

# **Ref. Topic** 

# **Status** 

- [1] Steelmaking textbook Genuine standard reference [2] EAF innovation/book Genuine Springer book 

- [3] EAF mathematical process model Genuine; DOI included 

# **Ref. Topic Status** 

||review||
|---|---|---|
|[4]|Foamy slag in EAF|Genuine and widely cited; verify exact<br>pages/volume|
|[5]|Computer vision textbook|Genuine|
|[6]|CNNs for industrial inspecton|Genuine; DOI included|
|[7]|YOLO original paper|Genuine; DOI included|
|[8]|MiDaS monocular depth|Genuine; DOI included|
|[9]|DPT dense predicton transformers|Genuine; DOI included|
|[10]|ZoeDepth|Genuine arXiv paper; check if you prefer ICCV<br>citaton|
|[11]|Depth Anything|Genuine arXiv/CVPR 2024 paper|
|[12]|Depth Anything V2|Genuine arXiv 2024 paper|
|[13]|PASCAL VOC metrics|Genuine; DOI included|
|[14]|COCO dataset/metrics|Genuine; DOI included|
|[15]|YOLOv4|Genuine arXiv paper; use only if relevant|
|[16]|OpenCV|Genuine sofware/library reference|
|[17]|PyTorch|Genuine NeurIPS paper|
|[18]|Hugging Face Transformers|Genuine; DOI included|
|[19]|Plotly|Sofware citaton; optonal|



# **Important Missing Citation: Depth Anything V3** 

For **Depth Anything V3** , I recommend one of the following approaches: 

# **If there is an official paper** 

Use: 

Author names, “Depth Anything V3: Full Title,” Journal/Conference, Year, DOI/arXiv. 

# **If there is only a GitHub repository** 

Use a software citation: 

Author/Organization, _Depth Anything V3 Repository_ , version number or commit hash, year, URL, accessed date. 

# **If there is no public citable source** 

Write: 

“A locally implemented experimental depth model, denoted here as DA3, was included for internal comparison.” 

Do **not** present it as a verified published model unless you can provide a stable citation. 

# **Final Recommendation** 

Before submission to **Steel Research International** , I recommend you verify the final references using one of: 

- CrossRef, 

- Scopus, 

- Web of Science, 

- Google Scholar, 

- Wiley reference checker, 

- Zotero/EndNote metadata lookup. 

The most urgent items to verify are: 

1. The exact YOLO version you used. 

2. The exact Depth Anything V2 checkpoint. 

3. The existence and citation details of Depth Anything V3. 

4. The exact page/volume details for Pretorius and Carlisle [4]. 

5. Whether ZoeDepth should be cited as arXiv or ICCV, depending on your journal preference. 


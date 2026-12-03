> **Reading note:** every passage that differs from `paper_template.md` is **bold**. All non-bold text is verbatim from the source. Equations in §3.5, §3.8 and §3.10 were blank placeholders in the source, so they are new in full. Strip the bold before submission.

# **Abstract**

Reliable monitoring of the hot heel in electric arc furnace steelmaking is important for assessing furnace condition, process stability, and operational efficiency. However, direct observation and quantitative assessment are challenging due to high temperatures, intense thermal radiation, dust, smoke, slag coverage, occlusions, and restricted optical access. This work presents a computer-vision-based pipeline for automatic hot-heel localization and apparent depth estimation from image and video data. A YOLO-based detector, fine-tuned for 100 epochs on annotated furnace images, is used to identify candidate hot-heel regions. When multiple candidates are detected, the bounding box **whose horizontal centre lies** closest to the furnace reference **position** is selected for subsequent analysis. **Monocular depth-estimation models, including Depth Anything V2, Depth Anything 3, and ZoeDepth, are fine-tuned on the same furnace imagery and applied to the full frame.** The resulting model-predicted depth maps are upsampled to the original image resolution and **sampled at** the detected hot-heel region. **A centre-point depth value is complemented by** a spatial consistency score derived from the coefficient of variation within the detected region. The pipeline generates annotated images, processed video outputs, depth-distribution histograms, and depth-over-time curves. The proposed approach demonstrates the feasibility of combining object detection and monocular depth estimation for AI-assisted visual monitoring of EAF operation. The results provide a basis for automated hot-heel observation and future integration into industrial decision-support systems, while highlighting the need for plant-specific calibration to obtain physically validated absolute depth measurements.

# **1. Introduction**

## **1.1 Background: Electric Arc Furnace Steelmaking**

Electric arc furnace steelmaking is a key production route for scrap-based steelmaking and is increasingly important in the context of resource efficiency, flexible steel production, and reduction of direct **CO₂** emissions compared with conventional integrated blast furnace routes [1–3]. In EAF operation, the hot heel, i.e., the retained molten metal after tapping, contributes to thermal stability, faster scrap melting, improved arc stability, and smoother process operation [1,2]. Hot-heel practice can also influence energy efficiency, refractory wear, slag-metal interaction, and the stability of subsequent charging and melting phases [2–4].

In the present work, the term hot heel refers to the visually observable high-temperature molten-metal region visible in furnace images. The proposed method does not directly measure the total retained liquid-steel mass or true bath depth. Instead, it estimates **image-based** descriptors and model-predicted apparent depth values associated with the visible hot-heel surface.

## **1.2 Motivation**

Direct visual monitoring of the EAF interior is difficult because of intense thermal radiation, smoke, dust, slag coverage, electrode obstruction, high dynamic range, camera contamination, and changing viewing geometry. Conventional EAF monitoring relies strongly on electrical, chemical, thermal, acoustic, and off-gas-related process information [2,3]. While these signals are essential for process control, they do not always provide direct spatial information about the visible furnace bath or hot-heel region. Computer vision and deep learning offer the potential to extract reproducible visual indicators from image data and have already shown strong performance in industrial inspection and automated feature extraction tasks [5,6].

## **1.3 Research Gap**

Deep learning-based object detection has become a standard approach for real-time localization tasks, with YOLO-type architectures being particularly relevant because of their favorable trade-off between speed and accuracy [7]. In parallel, monocular depth estimation has advanced substantially through dense prediction transformers, MiDaS, ZoeDepth, and Depth Anything models [8–12**,19**]. However, the physical reliability of monocular depth estimation in harsh metallurgical environments remains insufficiently investigated. EAF images differ strongly from natural-scene datasets because of saturation, thermal radiation, smoke, slag, low-texture molten surfaces, and non-standard camera viewpoints. Therefore, the combination of hot-heel localization, apparent depth estimation, spatial consistency analysis, and time-resolved visualization represents a relevant but underexplored research direction.

## **1.4 Objectives and Contributions**

This work contributes:

1. A complete image/video processing pipeline for AI-assisted hot-heel monitoring in EAF operation.

2. A YOLO-based detection module fine-tuned for visible hot-heel localization, building on real-time object detection principles [7] **and implemented with the Ultralytics YOLO26 framework [20]**.

3. A comparative analysis of monocular depth-estimation models, including Depth Anything V2, ZoeDepth, and **Depth Anything 3, each fine-tuned on furnace imagery**, for furnace-image analysis [**10,12,19**].

4. A depth-sampling and aggregation strategy using **centre-point** values, **region** statistics, and spatial consistency scoring.

5. Visualization outputs including annotated frames, depth-distribution histograms, and depth-over-time curves for process interpretation.

6. A discussion of the limitations of uncalibrated monocular depth estimation in EAF environments.

# **2. Related Work**

## **2.1 Process Monitoring in Electric Arc Furnace Steelmaking**

EAF process monitoring has traditionally relied on electrical measurements, energy input, arc behavior, chemical analysis, off-gas information, thermal signals, and empirical or mathematical process models [2,3]. Mathematical modeling has been widely used to describe energy transfer, melting behavior, slag-metal reactions, and process dynamics in EAF steelmaking [3]. Foamy slag behavior is also a central monitoring and control topic because it affects arc stability, energy transfer, refractory wear, and furnace efficiency [4].

## **2.2 Computer Vision in Metallurgical and Industrial Processes**

Computer vision has become an important tool for automated industrial monitoring, quality inspection, and feature extraction. Deep convolutional networks have been successfully applied in industrial inspection because they can learn task-specific features directly from image data [6]. However, metallurgical environments impose additional challenges, including high dynamic range, smoke, dust, thermal radiation, moving equipment, scarce annotated datasets, and strong domain shifts between plants and operating states. These challenges motivate task-specific training, robust validation, and careful interpretation of model outputs.

## **2.3 Object Detection for Industrial Monitoring**

YOLO introduced a single-stage object-detection framework that performs object localization and classification in a unified real-time network [7]. Such architectures are attractive for industrial monitoring because they can process images or video streams with low latency. For hot-heel monitoring, YOLO-style detection provides a practical way to localize visible molten regions before applying downstream depth-estimation or visualization modules. Standard object-detection metrics such as intersection over union, precision, recall, and mean average precision are commonly used in benchmark datasets such as PASCAL VOC and COCO [13,14].

## **2.4 Monocular Depth Estimation**

Monocular depth estimation aims to infer dense depth information from a single RGB image. MiDaS demonstrated robust zero-shot monocular depth estimation by mixing multiple training datasets [8]. Dense Prediction Transformers introduced transformer-based architectures for dense prediction tasks, including depth estimation [9]. ZoeDepth combined relative and metric depth estimation to improve zero-shot transfer to metric depth prediction [10]. More recently, Depth Anything and Depth Anything V2 have used large-scale data and foundation-model-inspired training strategies to improve generalization in monocular depth estimation [11,12]**, and Depth Anything 3 extended this family using a single plain transformer backbone with a unified depth-ray representation [19]**. Despite these advances, applying such models to EAF scenes is challenging because furnace images contain intense radiation, saturated regions, smoke, slag, and visual structures that differ strongly from the natural-scene data used to train most depth models.

The model outputs should be described as **model-predicted apparent depth estimates** unless validated against calibrated plant measurements. Without calibration, they should not be interpreted as direct physical measurements of the real hot-heel bath depth.

## **2.5 Research Gap Summary**

Existing literature demonstrates the relevance of EAF process modeling and monitoring [2,3], the potential of deep learning for industrial visual inspection [6], and the rapid progress of object detection and monocular depth estimation [7–12**,19**]. However, the combination of visible hot-heel localization, monocular apparent depth estimation, spatial consistency assessment, and time-resolved video visualization has not been sufficiently investigated for EAF operation. The present work addresses this gap by proposing and evaluating a modular deep-learning pipeline for AI-assisted hot-heel monitoring.

# **3. Methodology**

## **3.1 Overview of the Proposed Pipeline**

**Figure 1.** Proposed computer-vision pipeline for hot-heel monitoring in electric arc furnace operation. The pipeline accepts image batches or video streams, detects visible hot-heel candidates using a YOLO-based detector [7], selects the candidate closest to the furnace reference position, estimates model-predicted apparent depth **over the full frame** using **the** selected monocular depth-estimation models [8–12**,19**], **samples that depth map at the detected region,** and generates annotated outputs, depth histograms, and temporal depth curves.

**Workflow labels used in the figure:**

- **"furnace" (not "furnance")**
- **"confidence threshold"**
- **"Monocular Apparent Depth Estimation"**
- **"model-predicted depth map"**
- ***S* = 1 − min(*CV*, 1)**

## **3.2 Data Acquisition**

To avoid temporal data leakage, training, validation, and test sets should preferably be separated by video sequence, heat, tapping cycle, or recording campaign rather than by random frame-level splitting. Consecutive video frames are highly correlated, and random frame-level splitting can overestimate model generalization.

**The method by which the sparse ground-truth depth maps used for depth fine-tuning were generated must also be reported, together with how metric scale was established, since this determines whether the predicted depth values can be interpreted as absolute.**

**Table 1.**

| **Parameter** | **Value** |
|---|---|
| Process | Electric arc furnace steelmaking |
| Data type | RGB images/videos, thermal images if applicable |
| Number of images | *N*<sub>img</sub> |
| Number of videos | *N*<sub>vid</sub> |
| Number of heats/campaigns | *N*<sub>heat</sub> |
| Video frame rate | *f*<sub>video</sub> |
| Sampling rate used | *f*<sub>sample</sub> |
| Image **resolution** | *W* × *H* |
| Number of annotated hot-heel instances | *N*<sub>boxes</sub> |
| **Number of annotated furnace-top instances** | ***N*<sub>top</sub>** |
| Number of **negative** frames | *N*<sub>neg</sub> |
| Train/**validation**/test split | heat-wise or video-wise preferred |
| Camera **position** | roof/side/**inspection** port/control-room view |
| Major disturbances | smoke, dust, **saturation**, slag, electrode occlusion |
| **Sparse depth ground-truth source** | **...** |
| **Calibration information** | available/not available |

## **3.3 Hot-Heel Annotation and Labeling**

The visible hot-heel region was annotated using rectangular bounding boxes around the visually identifiable high-temperature molten-metal region. Frames with severe occlusion, complete saturation, or no visible hot heel were labeled as negative or uncertain samples, depending on the annotation protocol. In frames with multiple hot-heel-like regions, all visible candidates were annotated, while the inference pipeline subsequently selected the candidate closest to the furnace reference **position determined per frame**.

**A second object class, the furnace top, was additionally annotated. It is not an output of interest in itself, but its detected position provides the reference used by the candidate-selection rule in Section 3.5.**

## **3.4 Hot-Heel Detection Model**

A YOLO-based object detector was selected because YOLO formulates detection as a **single-stage** regression problem and is suitable for real-time image and video processing [7]. The model was **implemented with the Ultralytics YOLO26 framework [20],** initialized from pretrained weights, and fine-tuned for 100 epochs on the annotated hot-heel dataset. Predictions were filtered using a confidence threshold and **non-maximum** suppression.

**Table 2.**

| **Parameter** | **Value** |
|---|---|
| Detector | **YOLO26n (Ultralytics) [20]** |
| **Framework version/commit** | **...** |
| Pretraining | COCO/ImageNet/custom |
| Epochs | 100 |
| Input size | *H*<sub>in</sub> × *W*<sub>in</sub> |
| Batch size | ... |
| **Optimizer** | ... |
| **Initial** learning rate | ... |
| **Confidence** threshold | ... |
| NMS IoU threshold | ... |
| **Augmentations** | brightness, contrast, blur, scaling, cropping, **rotation** if applicable |
| **Split strategy** | **heat-wise/video-wise/frame-wise** |
| **GPU/CPU** | **...** |
| **Average inference time** | **...** |

## **3.5 Candidate Selection Strategy**

No external citation required; this is your own method.

$$b_i = \bigl(x_{1,i},\, y_{1,i},\, x_{2,i},\, y_{2,i}\bigr)$$

$$c_{x,i} = \frac{x_{1,i} + x_{2,i}}{2}, \qquad c_{y,i} = \frac{y_{1,i} + y_{2,i}}{2}$$

$$b^{*} = \arg\min_{b_i} \; \bigl| c_{x,i} - x_\text{furnace} \bigr|$$

$$(c_x, c_y) = \left( \left\lfloor \frac{x_1^{*} + x_2^{*}}{2} \right\rfloor,\; \left\lfloor \frac{y_1^{*} + y_2^{*}}{2} \right\rfloor \right)$$

**The criterion is horizontal only; the vertical centre $c_{y,i}$ does not influence selection and is used solely to locate the sampling point of the selected box. The reference abscissa is taken from the furnace-top detection of the same frame, with the image midpoint as fallback:**

$$
x_\text{furnace} =
\begin{cases}
\dfrac{x_1^\text{top} + x_2^\text{top}}{2}, & \text{if a furnace-top box is detected} \\[8pt]
\dfrac{W}{2}, & \text{otherwise}
\end{cases}
$$

Optional improved rule:

$$b^{*} = \arg\min_{b_i} \left[ (1-\alpha)\, \frac{\bigl| c_{x,i} - x_\text{furnace} \bigr|}{W} \; - \; \alpha \, s_i \right]$$

where *s<sub>i</sub>* is the detector confidence and *α* ∈ [0,1].

## **3.6 Image Preprocessing**

Frames were decoded using OpenCV [16], converted from BGR to RGB, resized to **a fixed square** input resolution, normalized using **ImageNet** mean and standard deviation values, and converted into float32 tensors. **The resize does not preserve aspect ratio, and the same preprocessing is applied to all depth models rather than each model's native preprocessing.** Neural-network inference was performed using PyTorch [17] and, **for Depth Anything V2,** the Hugging Face Transformers library [18]**; ZoeDepth is loaded through `torch.hub` and Depth Anything 3 through its published source API [19]**.

Relevant citations:

- OpenCV: [16]
- PyTorch: [17]
- Hugging Face Transformers: [18]

## **3.7 Monocular Apparent Depth Estimation Models**

**All three depth models were fine-tuned on the furnace dataset under identical supervision rather than used off the shelf, using sparse metric depth maps with a validity mask so that only annotated pixels contribute to the loss. Each model predicts a depth map for the full frame, which is bicubically upsampled to the original resolution before sampling.**

### **3.7.1 Depth Anything V2**

Depth Anything V2 was included as a recent monocular depth-estimation model designed for improved generalization [12]. The exact checkpoint, model variant, and inference settings should be reported.

### **3.7.2 Depth Anything 3**

**Depth Anything 3 was included as the most recent member of the Depth Anything family [19]. It uses a single plain transformer backbone with a unified depth-ray representation and supports monocular, multi-view, and pose-conditioned depth estimation. In the present pipeline it is operated in single-frame monocular mode, so its multi-view capability is not exercised. The exact checkpoint and version should be reported.**

### **3.7.3 ZoeDepth**

ZoeDepth was included as a monocular metric-depth baseline because it combines relative depth estimation with metric depth transfer [10]. Its architecture builds on the broader development of robust monocular depth estimation, including MiDaS and DPT-based dense prediction models [8,9].

**Table 3.**

| **Model** | **Backbone/Encoder** | **Output Interpretation** | **Implementation** | **Citation** |
|---|---|---|---|---|
| Depth Anything V2 | ViT/DPT-based, depending on checkpoint | **metric, fine-tuned on EAF depth** | Hugging Face Transformers | [12] |
| Depth Anything **3** | **plain transformer (DINO encoder), depth-ray representation** | **metric, fine-tuned on EAF depth** | **published source API, single-frame mode** | **[19]** |
| ZoeDepth | MiDaS/DPT-related backbone + metric binning | **metric, fine-tuned on EAF depth** | `torch.hub` | [10] |
| MiDaS/DPT background | DPT/transformer dense **prediction** | **relative** depth | literature background | [8,9] |

## **3.8 Depth Sampling and Spatial Consistency**

No external citation is necessary for your own consistency metric, but define it clearly. For each selected model *m*, with depth map *D<sub>m</sub>* **upsampled to the original frame resolution**, the **centre** depth is **the value of the single pixel at the centre of the selected box**:

$$d_m^{c} = D_m\bigl(c_y,\, c_x\bigr)$$

**No interpolation, local averaging, or masking is applied to this value.**

**Let $\Omega = \{(u,v) : x_1^{*} \le u < x_2^{*},\; y_1^{*} \le v < y_2^{*}\}$ denote the region pixel set.** The **region** mean depth is:

$$\mu_m = \frac{1}{|\Omega|} \sum_{(u,v) \in \Omega} D_m(v,u)$$

The **region** standard deviation is:

$$\sigma_m = \sqrt{ \frac{1}{|\Omega|} \sum_{(u,v) \in \Omega} \bigl( D_m(v,u) - \mu_m \bigr)^{2} }$$

The coefficient of variation is:

$$\mathrm{CV}_m = \frac{\sigma_m}{\mu_m}$$

The spatial consistency score is:

$$S_m = 1 - \min\left( \mathrm{CV}_m,\, 1 \right)$$

with $S_m \in [0,1]$, defined for $\mu_m > 0$ and for a non-empty region. **It is evaluated for the first selected model only in image mode, and is not evaluated in video mode.**

For multiple selected models:

$$\bar{d}^{\,c} = \frac{1}{|\mathcal{M}|} \sum_{m \in \mathcal{M}} d_m^{c}$$

**This is an average across models, not across pixels.**

**The minimum and maximum values reported alongside each result are taken over the full depth map, not over the detected region, and serve only as a display range:**

$$D_m^{\min} = \min_{(u,v)} D_m(v,u), \qquad D_m^{\max} = \max_{(u,v)} D_m(v,u)$$

These descriptors are used as model-predicted apparent depth indicators. Without calibration, they should not be interpreted as direct measurements of true hot-heel bath depth or retained molten-steel volume.

## **3.9 Output Generation and Visualization**

Annotated images and videos were generated using OpenCV [16]. Interactive depth histograms and temporal depth curves were generated for analysis and dashboard visualization. For journal submission, all interactive plots should be exported as static **high-resolution** figures according to Wiley figure requirements.

If you use Plotly and want to cite it, cite software documentation or the software package, but this is often not essential unless it is central to the method.

## **3.10 Evaluation Metrics**

Object-detection performance was evaluated using precision, recall, F1-score, intersection over union, and mean average precision. These metrics are widely used in object-detection benchmarks such as PASCAL VOC and COCO [13,14]:

$$\mathrm{Precision} = \frac{TP}{TP + FP}, \qquad
\mathrm{Recall} = \frac{TP}{TP + FN}, \qquad
F_1 = \frac{2 \cdot \mathrm{Precision} \cdot \mathrm{Recall}}{\mathrm{Precision} + \mathrm{Recall}}$$

$$\mathrm{IoU}(A,B) = \frac{|A \cap B|}{|A \cup B|}, \qquad
\mathrm{mAP} = \frac{1}{|C|}\sum_{c \in C} \mathrm{AP}_c$$

If reference depth is available:

$$\mathrm{AbsRel} = \frac{1}{|M|}\sum_{p \in M} \frac{|\hat{D}_p - D_p|}{D_p}, \qquad
\mathrm{RMSE} = \sqrt{ \frac{1}{|M|}\sum_{p \in M} \bigl(\hat{D}_p - D_p\bigr)^{2} }$$

If no reference depth is available, avoid using the word **accuracy**. Use:

- inter-model agreement,
- **region** spatial consistency,
- temporal smoothness,
- qualitative plausibility,
- correlation with known process events,
- comparison with operator observations.

# **4. Results and Discussion**

## **4.1 Detection Performance**

The YOLO-based detector was evaluated using standard object-detection metrics [7,13,14]. Since EAF scenes are strongly affected by visibility conditions, performance should be reported not only as an overall score but also under different image-quality categories, such as clear visibility, smoke/dust, slag coverage, saturation, glare, and electrode occlusion.

**Table 4.**

| **Test condition** | **Precision** | **Recall** | **F1-score** | **mAP@0.5** | **mAP@0.5:0.95** | **Number of frames** |
|---|---|---|---|---|---|---|
| Clear visibility | ... | ... | ... | ... | ... | ... |
| Smoke/dust | ... | ... | ... | ... | ... | ... |
| Slag-covered | ... | ... | ... | ... | ... | ... |
| Saturated/glare | ... | ... | ... | ... | ... | ... |
| Overall | ... | ... | ... | ... | ... | ... |

## **4.2 Apparent Depth Estimation and Inter-Model Comparison**

The depth-estimation stage was evaluated by comparing the model-predicted apparent depth values from **the fine-tuned** Depth Anything V2, ZoeDepth, and **Depth Anything 3** models. Since monocular depth estimation is inherently ill-posed and the furnace domain differs substantially from standard training datasets, the analysis focuses on consistency, temporal stability, and qualitative plausibility unless reference depth measurements are available [8–12**,19**].

**Table 5.**

| **Model** | **Centre depth / m** | **Region mean / m** | **Region std / m** | **Consistency score** | **Runtime / frame** | **Remarks** |
|---|---|---|---|---|---|---|
| Depth Anything V2 | ... | ... | ... | ... | ... | ... |
| Depth Anything **3** | ... | ... | ... | ... | ... | **single-frame mode** |
| ZoeDepth | ... | ... | ... | ... | ... | ... |

## **4.3 Spatial Consistency of Hot-Heel Depth**

A high spatial consistency score indicates that the predicted depth values within the detected hot-heel region are relatively homogeneous. Such cases may correspond to clearly visible molten-metal regions or stable model predictions. Low consistency scores may arise from slag coverage, smoke, overexposure, partial occlusion, or actual surface irregularity.

Therefore, the score is interpreted as a depth-map reliability indicator rather than a direct physical measure of hot-heel uniformity.

## **4.4 Depth Distribution for Image Batches**

Depth-distribution histograms allow comparison of the apparent depth ranges predicted by the different models. Outliers should be inspected visually to determine whether they originate from actual process variation, detection errors, model failures, or degraded image quality.

## **4.5 Temporal Depth Monitoring in Videos**

The temporal depth curves transform video data into time-resolved visual process indicators. Sudden deviations in model-predicted depth may indicate visibility loss, slag movement, scrap displacement, camera motion, changing illumination, electrode obstruction, or actual changes in the visible hot-heel surface. These curves should therefore be interpreted together with annotated frames and available process signals such as power input, oxygen injection, carbon injection, charging, tapping, or furnace tilting events [2,3].

## **4.6 Practical Relevance for EAF Operation**

The proposed system may support retrospective heat analysis, operator assistance, visual event logging, and development of data-driven process indicators. However, it should currently be understood as a decision-support and visual monitoring approach rather than a direct closed-loop control system. This distinction is important because absolute physical interpretation of monocular depth predictions requires calibration and validation.

## **4.7 Limitations**

The main limitation is the physical interpretation of monocular depth estimates. Monocular depth estimation has progressed substantially in recent years [8–12**,19**], but its application to EAF images remains challenging because of domain shift, saturation, thermal radiation, smoke, slag, and restricted viewing geometry. **Although the models were fine-tuned against metric supervision, the absolute scale of that supervision is inherited from the ground-truth generation procedure.** Without camera calibration, known furnace geometry, stereo reference data, laser measurements, or another independent reference, the predicted depth values cannot be interpreted as direct measurements of true hot-heel bath depth.

**A further limitation is that the reported depth is sampled from a single pixel of the depth map, which is a high-variance estimator on a saturated and low-texture molten surface; a robust region statistic would reduce this variance.**

# **5. Conclusion**

This study presented a deep-learning-based pipeline for AI-assisted hot-heel localization and apparent depth estimation in electric arc furnace steelmaking. The proposed method combines a YOLO-based detector [7**,20**] with multiple monocular depth-estimation models, including ZoeDepth**,** Depth Anything V2**, and Depth Anything 3** [10,12**,19**]**, each fine-tuned on furnace imagery**. By selecting the detected hot-heel candidate closest to the furnace reference **position** and extracting **centre-point** and **region-based** depth descriptors, the system converts image and video data into interpretable visual process indicators. The generated annotated frames, depth-distribution histograms, and temporal depth curves provide useful outputs for process observation, retrospective heat analysis, and potential operator-support applications.

The results are expected to demonstrate the feasibility of combining object detection and monocular depth estimation for furnace-image analysis. However, the absolute physical interpretation of the predicted depth values remains limited without plant-specific calibration or independent reference measurements. Therefore, the proposed method should currently be understood as a visual monitoring and decision-support approach rather than a direct measurement system for hot-heel bath depth or retained liquid-steel volume. Future work should focus on calibration with known furnace geometry, comparison with stereo or laser-based measurements, segmentation-based hot-heel representation, **robust region-based depth sampling in place of single-pixel sampling,** uncertainty estimation, multimodal integration with thermal and process data, and real-time industrial deployment.

# **Reference List**

Below is a cleaned reference list in a Wiley-compatible numbered style. Please still verify formatting against the final **Steel Research International** author guidelines.

## **EAF and Steelmaking References**

**[1]** R. J. Fruehan, Ed., *The Making, Shaping and Treating of Steel: Steelmaking and Refining Volume*, 11th ed., AISE Steel Foundation, Pittsburgh, PA, USA, 1998.

**[2]** Y. N. Toulouevski, I. Y. Zinurov, *Innovation in Electric Arc Furnaces: Scientific Basis for Selection*, Springer, Berlin, Germany, 2010.

**[3]** T. Hay, V.-V. Visuri, T. Echterhof, M. Aula, "A Review of Mathematical Process Models for the Electric Arc Furnace Process," *Steel Research International* **2021**, *92*, 2000395. DOI: 10.1002/srin.202000395

**[4]** E. B. Pretorius, R. C. Carlisle, "Foamy Slag Fundamentals and Their Practical Application to Electric Furnace Steelmaking," in *Proceedings of the Electric Furnace Conference*, Iron & Steel Society, 1998.

Note: Reference [4] is a genuine and widely cited EAF foamy-slag reference, but you should verify exact proceedings volume and page numbers before final submission.

## **Computer Vision and Deep Learning References**

**[5]** R. Szeliski, *Computer Vision: Algorithms and Applications*, 2nd ed., Springer, Cham, Switzerland, 2022.

**[6]** D. Weimer, B. Scholz-Reiter, M. Shpitalni, "Design of Deep Convolutional Neural Network Architectures for Automated Feature Extraction in Industrial Inspection," *CIRP Annals* **2016**, *65*, 417–420. DOI: 10.1016/j.cirp.2016.04.072

**[7]** J. Redmon, S. Divvala, R. Girshick, A. Farhadi, "You Only Look Once: Unified, Real-Time Object Detection," in *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition*, Las Vegas, NV, USA, 2016, pp. 779–788. DOI: 10.1109/CVPR.2016.91

**[8]** R. Ranftl, K. Lasinger, D. Hafner, K. Schindler, V. Koltun, "Towards Robust Monocular Depth Estimation: Mixing Datasets for Zero-Shot Cross-Dataset Transfer," *IEEE Transactions on Pattern Analysis and Machine Intelligence* **2022**, *44*, 1623–1637. DOI: 10.1109/TPAMI.2020.3019967

**[9]** R. Ranftl, A. Bochkovskiy, V. Koltun, "Vision Transformers for Dense Prediction," in *Proceedings of the IEEE/CVF International Conference on Computer Vision*, 2021, pp. 12179–12188. DOI: 10.1109/ICCV48922.2021.01196

**[10]** S. F. Bhat, R. Birkl, D. Wofk, P. Wonka, M. Müller, "ZoeDepth: Zero-Shot Transfer by **Combining Relative and Metric Depth," arXiv preprint arXiv:2302.12288, 2023.**

**[11]** L. Yang, B. Kang, Z. Huang, Z. Zhao, X. Xu, J. Feng, H. Zhao, "Depth Anything: Unleashing the Power of Large-Scale Unlabeled Data," in *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition*, 2024. arXiv:2401.10891

**[12]** L. Yang, B. Kang, Z. Huang, X. Xu, J. Feng, H. Zhao, "Depth Anything V2," **in *Advances in Neural Information Processing Systems*, 2024. arXiv:2406.09414**

**[19]** **H. Lin, S. Chen, J. H. Liew, D. Y. Chen, Z. Li, G. Shi, J. Feng, B. Kang, "Depth Anything 3: Recovering the Visual Space from Any Views," arXiv preprint arXiv:2511.10647, 2025.**

## **Object-Detection Metrics and Benchmarks**

**[13]** M. Everingham, S. M. A. Eslami, L. Van Gool, C. K. I. Williams, J. Winn, A. Zisserman, "The Pascal Visual Object Classes Challenge: A Retrospective," *International Journal of Computer Vision* **2015**, *111*, 98–136. DOI: 10.1007/s11263-014-0733-5

**[14]** T.-Y. Lin, M. Maire, S. Belongie, J. Hays, P. Perona, D. Ramanan, P. Dollár, C. L. Zitnick, "Microsoft COCO: Common Objects in Context," in *Computer Vision – ECCV 2014*, Springer, Cham, Switzerland, 2014, pp. 740–755. DOI: 10.1007/978-3-319-10602-1_48

**[15]** A. Bochkovskiy, C.-Y. Wang, H.-Y. M. Liao, "YOLOv4: Optimal Speed and Accuracy of **Object Detection," arXiv preprint arXiv:2004.10934, 2020.**

Use [15] only if you discuss YOLOv4 or YOLO evolution. **The detector actually used in this work is cited as [20].**

## **Software and Implementation References**

**[16]** G. Bradski, "The OpenCV Library," *Dr. Dobb's Journal of Software Tools* **2000**.

**[17]** A. Paszke, S. Gross, F. Massa, A. Lerer, J. Bradbury, G. Chanan, T. Killeen, Z. Lin, N. Gimelshein, L. Antiga, et al., "PyTorch: An Imperative Style, High-Performance Deep Learning Library," in *Advances in Neural Information Processing Systems*, 2019, *32*.

**[18]** T. Wolf, L. Debut, V. Sanh, J. Chaumond, C. Delangue, A. Moi, P. Cistac, T. Rault, R. Louf, M. Funtowicz, et al., "Transformers: State-of-the-Art Natural Language Processing," in *Proceedings of the 2020 Conference on Empirical Methods in Natural Language Processing: System Demonstrations*, 2020, pp. 38–45. DOI: 10.18653/v1/2020.emnlp-demos.6

**[20]** **Ultralytics, *YOLO26*, software, version/commit to be specified, 2025. Available: https://github.com/ultralytics/ultralytics**

Optional, only if you explicitly mention Plotly:

**[21]** Plotly Technologies Inc., *Collaborative Data Science*, Montréal, QC, Canada, 2015. Available: https://plot.ly

## **Citation Cross-Check Status**

| **Ref.** | **Topic** | **Status** |
|---|---|---|
| [1] | Steelmaking textbook | Genuine standard reference |
| [2] | EAF innovation/book | Genuine Springer book |
| [3] | EAF mathematical process model **review** | Genuine; DOI included |
| [4] | Foamy slag in EAF | Genuine and widely cited; verify exact pages/volume |
| [5] | Computer vision textbook | Genuine |
| [6] | CNNs for industrial **inspection** | Genuine; DOI included |
| [7] | YOLO original paper | Genuine; DOI included |
| [8] | MiDaS monocular depth | Genuine; DOI included |
| [9] | DPT dense **prediction** transformers | Genuine; DOI included |
| [10] | ZoeDepth | Genuine arXiv paper; **arXiv is the correct and only venue** |
| [11] | Depth Anything | Genuine arXiv/CVPR 2024 paper |
| [12] | Depth Anything V2 | **Genuine; NeurIPS 2024** |
| [13] | PASCAL VOC metrics | Genuine; DOI included |
| [14] | COCO dataset/metrics | Genuine; DOI included |
| [15] | YOLOv4 | Genuine arXiv paper; use only if relevant |
| [16] | OpenCV | Genuine **software**/library reference |
| [17] | PyTorch | Genuine NeurIPS paper |
| [18] | Hugging Face Transformers | Genuine; DOI included **— DA2 path only** |
| **[19]** | **Depth Anything 3** | **Genuine arXiv 2025 paper; cite as a published method** |
| **[20]** | **Ultralytics YOLO26** | **Software citation — supply exact version/commit** |
| [21] | Plotly | **Software** citation; **optional** |

## **Final Recommendation**

Before submission to **Steel Research International**, I recommend you verify the final references using one of:

- CrossRef,
- Scopus,
- Web of Science,
- Google Scholar,
- Wiley reference checker,
- Zotero/EndNote metadata lookup.

The most urgent items to verify are:

1. The exact **Ultralytics YOLO26 version/commit** you used.

2. The exact Depth Anything V2 checkpoint.

3. The exact **Depth Anything 3 checkpoint and version**.

4. The exact page/volume details for Pretorius and Carlisle [4].

5. **The provenance of the sparse ground-truth depth maps and how metric scale was established.**

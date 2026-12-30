# Draw2Development

Turn a hand-drawn UI sketch into front-end code for HTML/CSS, React, Vue.js, or Angular.

[IEEE Xplore](https://ieeexplore.ieee.org/document/11823056) · [DOI](https://doi.org/10.1109/CICON71191.2026.11823056)

Draw2Development is a rapid prototyping tool built as a seventh-semester B.Tech project at **Dharmsinh Desai University**. A custom-trained YOLOv8m detector locates UI components in a sketch. The backend converts those detections into a JSON layout, which Gemini uses to generate code for the selected framework.

## Source code

Both parts of the application are on `main`. Clone the repository once to get both directories.

| Directory | Purpose | Entry point |
| --- | --- | --- |
| [backend/](backend/) | Flask API, YOLOv8m detection, JSON layout, and Gemini integration | [app.py](backend/app.py) |
| [frontend/](frontend/) | React interface for sketch uploads and generated code | [main.jsx](frontend/src/main.jsx) |

The trained YOLO weights and Gemini API key are separate prerequisites. The merged source files do not include either.

## How it works

1. **Upload** a sketch and select HTML/CSS, React, Vue.js, or Angular.
2. **Detect** UI components in the preprocessed image using YOLOv8m.
3. **Build** a JSON layout from component labels and bounding boxes.
4. **Generate** code with Gemini using the layout and selected framework.
5. **Review** the generated code in the web interface.

For example, a login sketch might contain two text fields and a button. The JSON records each component's type and position so the generator can place the button below the fields. You can inspect the JSON to see whether a missing field was lost during detection or code generation.

## Technology stack

| Layer | Technologies |
| --- | --- |
| Web interface | React, CSS |
| Backend | Python, Flask |
| Detection and image processing | YOLOv8m, PyTorch, OpenCV, NumPy |
| Code generation | Google Gemini API |
| Research tools | Label Studio, Google Colab |

> **Model versions**  
> The CICON manuscript reports `gemini-2.5-flash` for code generation. The [backend configuration](backend/config/settings.py) specifies `gemini-1.5-flash`. The original run has not been independently verified. The detection metrics below come from YOLOv8m.

## Research dataset

The study used **200 hand-drawn sketches** covering **12 UI component classes**, including buttons, text fields, and labels. The team manually annotated training images in Label Studio and converted the annotations to YOLO format.

| Split | Sketches | Share |
| --- | ---: | ---: |
| Training | 160 | 80% |
| Validation | 20 | 10% |
| Test | 20 | 10% |
| **Total** | **200** | **100%** |

## Detection results

The paper reports the following results for the YOLOv8m component detector.

| Metric | Reported value |
| --- | ---: |
| mAP@0.5 | **85.22%** |
| mAP@0.5:0.95 | 62.20% |
| Precision | 89.93% |
| Recall | 76.88% |
| Detector inference time | 9.93 ms |

These metrics measure how well the detector identifies and locates UI components. The paper demonstrates code generation separately. The 9.93 ms timing excludes the Gemini request and the rest of the web application.

At 76.88% recall, the detector missed roughly 23% of annotated components under the evaluation settings. Compare the generated layout with the sketch and test the code before using it in an application.

## Team

| Contributor | Responsibilities |
| --- | --- |
| [Dhruvi Patel](https://github.com/Dhruviptl26) | Flask backend and APIs, database integration, Gemini integration, system testing, and deployment |
| [Bhargav Makwana](https://github.com/MakwanaBhargav026) | React interface, dataset preparation and annotation, YOLOv8m training, detection pipeline, and model evaluation |

Both contributors worked on project planning, system design, debugging, testing, and documentation.

## Research publication

**[Draw2Development: Converting Hand-Drawn UI Sketches Into Front-End Code Using YOLOv8 and LLMs](https://ieeexplore.ieee.org/document/11823056)**  
Dhruvi Patel, Bhargav Makwana, and Deepak Vegda

2026 International Conference on Converging Intelligence (CICON), Gandhinagar, India, 8–10 October 2026, pp. 1–6. Published on IEEE Xplore on 18 December 2026.

[Read on IEEE Xplore](https://ieeexplore.ieee.org/document/11823056) · [DOI 10.1109/CICON71191.2026.11823056](https://doi.org/10.1109/CICON71191.2026.11823056)

### BibTeX

```bibtex
@inproceedings{patel2026draw2development,
  author    = {Patel, Dhruvi and Makwana, Bhargav and Vegda, Deepak},
  title     = {{Draw2Development}: Converting Hand-Drawn {UI} Sketches Into Front-End Code Using {YOLOv8} and {LLMs}},
  booktitle = {2026 International Conference on Converging Intelligence (CICON)},
  year      = {2026},
  pages     = {1--6},
  publisher = {IEEE},
  doi       = {10.1109/CICON71191.2026.11823056}
}
```

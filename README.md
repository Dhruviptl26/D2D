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

The trained weights are included at [backend/models/best.pt](backend/models/best.pt) (49.64 MiB). The YOLO service locates them relative to its own file.

**Current status** — The React interface shows sample code. Its [Generate Code handler](frontend/src/D2D.jsx) simulates generation. Use the Flask endpoint below to test the actual pipeline.

## Local setup on Windows

Use PowerShell with Git, Python 3.12 and Node.js 22. Run the first two commands only for a fresh clone.

```powershell
git clone https://github.com/Dhruviptl26/D2D.git
Set-Location D2D
```

### Backend

From the repository root, install the dependencies. The settings module also needs `python-dotenv`, which is missing from the current requirements file.

```powershell
Set-Location backend
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt python-dotenv
.\.venv\Scripts\python.exe -c "from services.yolo_services import model; print(model.names)"
```

The last command loads the weights and prints the class names without calling Gemini. Create a local `backend/.env` file containing `GEMINI_API_KEY=your_key_here`. Keep it out of Git. Check [settings.py](backend/config/settings.py) and select a model available to your API key before testing generation.

```powershell
.\.venv\Scripts\python.exe app.py
```

Keep this development server local. In a second terminal, replace the example path with your sketch and send a multipart request.

```powershell
curl.exe -F "image=@C:\path\to\sketch.png" -F "language=React" http://127.0.0.1:5000/generate
```

Flask runs YOLO detection, converts the boxes to JSON, and sends the layout and requested language to Gemini. A successful response contains `status`, `language`, and `generated_code`.

### Frontend demo

From the repository root in a separate terminal, run the following commands and open the local URL printed by Vite.

```powershell
Set-Location frontend
npm ci
npm run dev
```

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

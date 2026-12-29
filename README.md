# GrainCheck — Streamlit rice identification

Browser app using the supplied PK-1121 vs 1509 classifier and its original `rice.py` feature/segmentation code.

## Deploy to Streamlit Community Cloud

1. Create/sign in to GitHub: https://github.com
2. Create a **new public repository** named `graincheck`.
3. Upload these four files from this folder to the repository root:
   - `app.py`
   - `rice.py`
   - `model.joblib`
   - `requirements.txt`
4. Open https://share.streamlit.io/
5. Choose **Create app** (or **Deploy an app**).
6. Select your GitHub repository `graincheck`, branch `main`, and main file path `app.py`.
7. Click **Deploy**. Wait for the app to build; Streamlit will give you a public `*.streamlit.app` URL.

## Run locally (optional)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Important model limitation

The source project's README reports approximately 55% balanced accuracy on held-out testing (50% is chance-level for two classes). This is a prototype, not a commercial grading tool. Do not use its output for purchasing, pricing, export certification, or other consequential quality decisions.

Images are processed in memory and not stored by this application. On Streamlit Community Cloud, the uploaded image is transmitted to the hosted app for processing.

"""
S-PATH Web Application
Transfusionsrisiko-Vorhersage mit lokalen Daten
"""

from fastapi import FastAPI, UploadFile, File, HTTPException, Form
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
import pandas as pd
import numpy as np
from io import BytesIO
from pathlib import Path
from typing import Optional
import json

from spath_model import SPathModel, get_feature_definitions

app = FastAPI(
    title="S-PATH Transfusionsrisiko",
    description="Vorhersage des chirurgischen Transfusionsrisikos mit dem S-PATH Algorithmus",
    version="1.0.0"
)

# CORS für lokale Entwicklung
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Globales Modell
model = SPathModel()

# Prüfen ob ein gespeichertes Modell existiert
MODEL_PATH = Path("models")
if (MODEL_PATH / "spath_model.joblib").exists():
    try:
        model.load(str(MODEL_PATH))
        print("Gespeichertes Modell geladen.")
    except Exception as e:
        print(f"Konnte gespeichertes Modell nicht laden: {e}")


def read_uploaded_file(file: UploadFile) -> pd.DataFrame:
    """Lese hochgeladene CSV oder Excel Datei."""
    content = file.file.read()
    filename = file.filename.lower()

    try:
        if filename.endswith('.csv'):
            # Versuche verschiedene Encodings und Separatoren
            for encoding in ['utf-8', 'latin-1', 'cp1252']:
                for sep in [',', ';', '\t']:
                    try:
                        df = pd.read_csv(BytesIO(content), encoding=encoding, sep=sep)
                        if len(df.columns) > 1:
                            return df
                    except:
                        continue
            # Fallback
            df = pd.read_csv(BytesIO(content))
        elif filename.endswith(('.xlsx', '.xls')):
            df = pd.read_excel(BytesIO(content))
        else:
            raise ValueError("Nicht unterstütztes Dateiformat. Bitte CSV oder Excel verwenden.")

        return df
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Fehler beim Lesen der Datei: {str(e)}")


@app.get("/", response_class=HTMLResponse)
async def home():
    """Hauptseite mit Web-Interface."""
    html_path = Path(__file__).parent / "templates" / "index.html"
    if html_path.exists():
        return html_path.read_text(encoding='utf-8')
    else:
        return "<h1>S-PATH Transfusionsrisiko</h1><p>Template nicht gefunden.</p>"


@app.get("/api/status")
async def get_status():
    """API Status und Modellinfo."""
    return {
        "status": "online",
        "model_trained": model.is_trained,
        "training_stats": model.training_stats if model.is_trained else None,
        "features": model.feature_names if model.is_trained else []
    }


@app.get("/api/features")
async def get_features():
    """Verfügbare Features und deren Beschreibung."""
    return get_feature_definitions()


@app.post("/api/train")
async def train_model(
    file: UploadFile = File(...),
    target_column: str = Form(default="transfusion")
):
    """
    Trainiere das S-PATH Modell mit lokalen Daten.

    - **file**: CSV oder Excel Datei mit Trainingsdaten
    - **target_column**: Name der Spalte mit der Zielvariable (Transfusion ja/nein)
    """
    try:
        df = read_uploaded_file(file)

        # Training durchführen
        stats = model.train(df, target_column=target_column)

        # Modell speichern
        model.save(str(MODEL_PATH))

        return {
            "success": True,
            "message": "Modell erfolgreich trainiert und gespeichert.",
            "statistics": stats,
            "feature_importance": model.get_feature_importance()
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Trainingsfehler: {str(e)}")


@app.post("/api/predict")
async def predict(file: UploadFile = File(...)):
    """
    Vorhersage des Transfusionsrisikos für neue Patienten.

    - **file**: CSV oder Excel Datei mit Patientendaten
    """
    if not model.is_trained:
        raise HTTPException(
            status_code=400,
            detail="Modell wurde noch nicht trainiert. Bitte zuerst Trainingsdaten hochladen."
        )

    try:
        df = read_uploaded_file(file)
        results = model.predict(df)

        # Original-Daten mit Ergebnissen kombinieren für Anzeige
        combined = df.copy()
        combined['transfusion_risk_percent'] = results['transfusion_probability_percent'].round(1)
        combined['risk_category'] = results['risk_category']
        combined['recommend_type_screen'] = results['recommend_type_screen']

        # Statistiken
        stats = {
            'total_patients': len(results),
            'mean_risk': float(results['transfusion_probability_percent'].mean()),
            'median_risk': float(results['transfusion_probability_percent'].median()),
            'high_risk_count': int((results['transfusion_probability'] >= 0.3).sum()),
            'type_screen_recommended': int(results['recommend_type_screen'].sum()),
            'risk_distribution': results['risk_category'].value_counts().to_dict()
        }

        return {
            "success": True,
            "statistics": stats,
            "predictions": results.to_dict(orient='records'),
            "data_preview": combined.head(100).to_dict(orient='records')
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Vorhersagefehler: {str(e)}")


@app.post("/api/predict/single")
async def predict_single(patient_data: dict):
    """
    Vorhersage für einen einzelnen Patienten.

    Body: JSON mit Patientendaten
    """
    if not model.is_trained:
        raise HTTPException(
            status_code=400,
            detail="Modell wurde noch nicht trainiert."
        )

    try:
        result = model.predict_single(patient_data)
        return {
            "success": True,
            "prediction": result
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/api/model")
async def delete_model():
    """Lösche das trainierte Modell."""
    global model
    model = SPathModel()

    # Gespeichertes Modell löschen
    if MODEL_PATH.exists():
        import shutil
        shutil.rmtree(MODEL_PATH)

    return {"success": True, "message": "Modell gelöscht."}


@app.get("/api/download/template")
async def download_template():
    """Download einer Beispiel-CSV-Vorlage."""
    template_data = {
        'age': [65, 45, 72, 58],
        'sex': ['M', 'F', 'M', 'F'],
        'weight': [80, 65, 75, 90],
        'height': [175, 165, 170, 160],
        'hematocrit': [38, 42, 35, 40],
        'hemoglobin': [12.5, 14.0, 11.5, 13.5],
        'platelet_count': [250, 180, 150, 220],
        'inr': [1.0, 1.1, 1.3, 1.0],
        'creatinine': [1.0, 0.9, 1.5, 1.1],
        'hypertension': [1, 0, 1, 1],
        'diabetes': [1, 0, 0, 1],
        'chf': [0, 0, 1, 0],
        'copd': [0, 1, 0, 0],
        'asa_class': [3, 2, 4, 3],
        'elective': [1, 1, 0, 1],
        'transfusion': [1, 0, 1, 0]  # Zielvariable für Training
    }

    df = pd.DataFrame(template_data)
    csv_content = df.to_csv(index=False)

    return JSONResponse(
        content={"csv_content": csv_content, "filename": "spath_template.csv"},
        headers={"Content-Disposition": "attachment; filename=spath_template.csv"}
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

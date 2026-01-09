# S-PATH Transfusionsrisiko-Vorhersage

Web-Anwendung zur Vorhersage des chirurgischen Transfusionsrisikos basierend auf dem S-PATH (Surgical Personalized Anticipation of Transfusion Hazard) Algorithmus.

## Referenz

> Lou SS et al. "Personalized surgical transfusion risk prediction using machine learning to guide preoperative type and screen orders." *Anesthesiology*. 2022;137(1):55-66.

## Features

- **Lokales Training**: Trainieren Sie das Modell mit Ihren eigenen Patientendaten
- **CSV/Excel-Import**: Unterstützung für gängige Datenformate
- **Batch-Vorhersage**: Risikobewertung für mehrere Patienten gleichzeitig
- **Einzelpatient-Modus**: Manuelle Eingabe für Einzelfälle
- **Risikokategorien**: Klare Empfehlungen für Type & Screen Entscheidungen
- **Datenschutz**: Alle Daten bleiben lokal auf Ihrem Server

## Installation

### Voraussetzungen

- Python 3.8+
- pip

### Setup

```bash
# Repository klonen
git clone <repository-url>
cd Coffee

# Virtuelle Umgebung erstellen (empfohlen)
python -m venv venv
source venv/bin/activate  # Linux/Mac
# oder: venv\Scripts\activate  # Windows

# Abhängigkeiten installieren
pip install -r requirements.txt
```

### Starten

```bash
# Entwicklungsserver starten
python app.py
```

Die Anwendung ist dann unter http://localhost:8000 erreichbar.

Alternativ mit uvicorn:

```bash
uvicorn app:app --reload --host 0.0.0.0 --port 8000
```

## Verwendung

### 1. Training

1. Navigieren Sie zum Tab "Training"
2. Laden Sie Ihre Trainingsdaten als CSV oder Excel hoch
3. Geben Sie den Namen der Zielvariablen-Spalte an (z.B. "transfusion")
4. Klicken Sie auf "Modell trainieren"

### 2. Batch-Vorhersage

1. Navigieren Sie zum Tab "Vorhersage"
2. Laden Sie eine Datei mit Patientendaten hoch
3. Klicken Sie auf "Vorhersage starten"
4. Sehen Sie die Ergebnisse mit Risikokategorien

### 3. Einzelpatient

1. Navigieren Sie zum Tab "Einzelpatient"
2. Füllen Sie die verfügbaren Felder aus
3. Klicken Sie auf "Risiko berechnen"

## Datenformat

### Unterstützte Features

| Feature | Beschreibung | Typ |
|---------|--------------|-----|
| age | Alter (Jahre) | numerisch |
| sex | Geschlecht (M/F) | kategorisch |
| weight | Gewicht (kg) | numerisch |
| height | Größe (cm) | numerisch |
| hematocrit | Hämatokrit (%) | numerisch |
| hemoglobin | Hämoglobin (g/dL) | numerisch |
| platelet_count | Thrombozyten (×10³/µL) | numerisch |
| inr | INR | numerisch |
| ptt | PTT (Sekunden) | numerisch |
| creatinine | Kreatinin (mg/dL) | numerisch |
| sodium | Natrium (mEq/L) | numerisch |
| albumin | Albumin (g/dL) | numerisch |
| bilirubin | Bilirubin (mg/dL) | numerisch |
| hypertension | Hypertonie | binär (0/1) |
| diabetes | Diabetes mellitus | binär (0/1) |
| chf | Herzinsuffizienz | binär (0/1) |
| copd | COPD | binär (0/1) |
| smoking | Raucher | binär (0/1) |
| dialysis | Dialysepflichtig | binär (0/1) |
| asa_class | ASA-Klasse (1-5) | numerisch |
| elective | Elektiver Eingriff | binär (0/1) |
| transfusion | Transfusion erhalten (Zielvariable) | binär (0/1) |

### Beispiel CSV

```csv
age,sex,weight,height,hematocrit,hemoglobin,platelet_count,inr,creatinine,hypertension,diabetes,asa_class,elective,transfusion
65,M,80,175,38,12.5,250,1.0,1.0,1,1,3,1,1
45,F,65,165,42,14.0,180,1.1,0.9,0,0,2,1,0
```

Eine Beispiel-Vorlage kann in der App heruntergeladen werden.

## Risikokategorien

| Kategorie | Wahrscheinlichkeit | Empfehlung |
|-----------|-------------------|------------|
| Sehr niedrig | < 5% | Kein Type & Screen nötig |
| Niedrig | 5-15% | Type & Screen empfohlen |
| Moderat | 15-30% | Type & Screen + Kreuzprobe bereithalten |
| Erhöht | 30-50% | Blutprodukte reservieren |
| Hoch | > 50% | Blutprodukte im OP bereitstellen |

## API Endpoints

| Endpoint | Methode | Beschreibung |
|----------|---------|--------------|
| `/api/status` | GET | Modellstatus und Statistiken |
| `/api/features` | GET | Verfügbare Features |
| `/api/train` | POST | Modell trainieren |
| `/api/predict` | POST | Batch-Vorhersage |
| `/api/predict/single` | POST | Einzelvorhersage |
| `/api/download/template` | GET | Vorlage herunterladen |
| `/api/model` | DELETE | Modell löschen |

## Technologie

- **Backend**: FastAPI (Python)
- **ML**: XGBoost, scikit-learn
- **Frontend**: Vanilla HTML/CSS/JavaScript
- **Datenverarbeitung**: Pandas, NumPy

## Hinweise

- Diese Vorhersagen dienen nur zur Unterstützung der klinischen Entscheidungsfindung
- Die endgültige Entscheidung über Blutprodukt-Bestellungen liegt beim behandelnden Arzt
- Das Modell sollte mit repräsentativen lokalen Daten trainiert werden

## Lizenz

MIT

---

## Zusätzlich: Espresso Grind Optimizer

Im Ordner befindet sich auch ein einfacher Espresso Grind Optimizer (`index.html` im Root).
Öffnen Sie die Datei direkt im Browser für ein Tool zur Optimierung von Espresso-Einstellungen.

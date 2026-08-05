@echo off

echo =========================
echo Sprawdzanie venv...
echo =========================

IF NOT EXIST ".venv" (
    echo Brak venv. Tworzenie...
    python -m venv .venv
)

echo =========================
echo Aktywacja venv...
echo =========================

call .venv\Scripts\activate

echo =========================
echo Aktualizacja pip...
echo =========================

python -m pip install --upgrade pip

echo =========================
echo Instalowanie zaleznosci...
echo =========================

python -m pip install -r requirements.txt

echo =========================
echo Sprawdzanie wersji...
echo =========================

python venv_check.py

echo Uruchamianie kontenerow...

echo narazie chuj z docker compose up -d

echo =========================
echo Uruchamianie YOLO
echo =========================

python mainYOLOscript_test.py

pause
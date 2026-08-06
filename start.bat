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

python -m settings.venv_check

echo =========================
echo Uruchamianie kontenerow...
echo =========================

docker compose up -d

echo =========================
echo Uruchamianie
echo =========================

start "" cmd /k "python -m main"

pause
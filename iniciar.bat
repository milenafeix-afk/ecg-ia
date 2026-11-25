@echo off
REM Abre o site de analise de ECG: de dois cliques neste arquivo.
REM Para desligar o site, feche esta janela preta (ou aperte Ctrl+C nela).
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Ambiente nao encontrado. Rode antes os comandos de instalacao do README.
  pause
  exit /b 1
)
echo Iniciando o site... o navegador vai abrir sozinho em alguns segundos.
echo Para DESLIGAR o site, feche esta janela.
start "" cmd /c "timeout /t 5 /nobreak >nul & start http://localhost:8000"
".venv\Scripts\python.exe" -m uvicorn backend.app:app --port 8000
pause

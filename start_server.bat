@echo off
echo Activating virtual environment...
call venv-IRP\Scripts\activate

echo Starting Flask server...
python run.py

pause
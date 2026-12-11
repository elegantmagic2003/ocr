@echo off
setlocal

set "BASE=%~dp0"
set "PYTHON=%BASE%..\translation-runtime\python.exe"
set "SCRIPT=%BASE%..\translate_pdf.py"
set "INPUT=%BASE%input"
set "OUTPUT=%BASE%output"
set "FAILED=0"

if not exist "%PYTHON%" (
    echo Python environment not found: "%PYTHON%"
    exit /b 1
)

if not exist "%INPUT%\*.pdf" (
    echo No PDF files found in "%INPUT%"
    exit /b 0
)

if not exist "%OUTPUT%" mkdir "%OUTPUT%"

for %%F in ("%INPUT%\*.pdf") do (
    if exist "%%~fF" (
        echo.
        echo Translating: %%~nxF
        "%PYTHON%" -X utf8 "%SCRIPT%" "%%~fF" -o "%OUTPUT%\%%~nF_vi.pdf"
        if errorlevel 1 (
            echo Failed: %%~nxF
            set "FAILED=1"
        )
    )
)

echo.
if "%FAILED%"=="1" (
    echo Finished with errors. Check the messages above.
    exit /b 1
)
echo Finished. Translated PDFs are in "%OUTPUT%".
exit /b 0

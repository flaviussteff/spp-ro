@echo off
setlocal EnableDelayedExpansion
chcp 65001 >nul
cd /d "%~dp0"
title SPP-Ro - curatarea ConstitutionEval-Ro
if not exist logs mkdir logs

REM ---------------------------------------------------------------------------
REM  Curatarea ConstitutionEval-Ro din 18.11.2026 (NU reantreneaza nimic).
REM
REM   1. aplica data\eval\ce_corrections.tsv cu src\apply_ce_corrections.py: elimina itemii exagerati sau cu gold gresit
REM      si corecteaza textul stricat (litere chirilice / chinezesti / arabe, s t cu sedila); intai arata lista si asteapta
REM   2. src\eval_constitution.py: scorarea completa a modelelor pe setul curatat (GPU, ~30 min; textul unor itemi s-a
REM      schimbat, deci --stats-only nu ajunge)
REM   3. src\build_constitution_eval.py --stage review: pagina HTML de revizie, refacuta pe setul nou
REM   4. src\report_results.py: evals\RESULTS.md + sectiunile generate din README.md
REM
REM  Decizia (ce itemi se elimina) o iei editand data\eval\ce_corrections.tsv INAINTE de rulare: # in fata unei linii
REM  = linia nu se aplica. Documentul cu itemii: Desktop\ConstitutionEval-Ro_itemi_exagerati.docx.
REM  NU rula din nou --stage finalize: ar completa articolele la 100 de itemi cu candidati nerevizuiti.
REM  Log: logs\ce_cleanup.log. Nu publica nimic pe Hugging Face si nu face commit.
REM ---------------------------------------------------------------------------
set LOG=logs\ce_cleanup.log
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
for /f "usebackq delims=" %%i in (`py -c "import datetime;print(datetime.datetime.now().strftime('%%Y%%m%%d_%%H%%M'))"`) do set STAMP=%%i
if not defined STAMP set STAMP=backup
set BACKUP=data\eval\backup_before_cleanup_%STAMP%

call :banner "SPP-Ro: curatarea ConstitutionEval-Ro   %date% %time%"
echo ===== CE CLEANUP START %date% %time% >> %LOG%
if not exist data\eval\ce_corrections.tsv (
    echo [ERROR] lipseste data\eval\ce_corrections.tsv
    goto :err
)

call :stamp "[1/5] Lista corecturilor (dry-run, nu scrie nimic)"
py src\apply_ce_corrections.py --dry-run
if errorlevel 1 goto :err
echo.
echo  Verifica lista de mai sus. Apasa o tasta ca sa o aplici sau inchide fereastra ca sa renunti.
pause >nul

call :stamp "[2/5] Backup + aplicarea corecturilor"
mkdir "%BACKUP%" 2>nul
copy /y data\eval\constitution_eval_ro.jsonl "%BACKUP%\" >nul
copy /y data\eval\ce_build\items.jsonl "%BACKUP%\" >nul
copy /y evals\thesis_constitution_eval_report.json "%BACKUP%\" >nul
echo        backup in %BACKUP%
call :run "src\apply_ce_corrections.py" || goto :err

nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits > logs\gpu_mem.tmp 2>nul
set GPUMEM=
set /p GPUMEM=<logs\gpu_mem.tmp
if defined GPUMEM if !GPUMEM! GTR 3000 (
    echo [ATENTIE] GPU-ul are deja !GPUMEM! MiB ocupati - probabil ruleaza un antrenament.
    echo           Opreste-l intai. Apasa o tasta pentru a continua oricum sau inchide fereastra.
    pause >nul
)

call :stamp "[3/5] ConstitutionEval-Ro: scorarea completa a modelelor pe setul curatat (GPU, ~30 min)"
call :run "src\eval_constitution.py" || goto :err

call :stamp "[4/5] Pagina HTML de revizie a benchmark-ului"
call :run "src\build_constitution_eval.py --stage review" || goto :err

call :stamp "[5/5] evals\RESULTS.md + sectiunile generate din README.md"
echo ----- %date% %time% src\report_results.py >> %LOG%
py src\report_results.py > logs\report_results.tmp 2>&1
set RC=!errorlevel!
type logs\report_results.tmp >> %LOG%
type logs\report_results.tmp
if not "!RC!"=="0" (
    echo   [ERROR] src\report_results.py a esuat - vezi %LOG%
    goto :err
)

call :banner "GATA %date% %time%"
echo ===== CE CLEANUP DONE %date% %time% >> %LOG%
echo  Verifica evals\RESULTS.md, apoi git diff; commit-ul si upload-ul pe Hugging Face le faci tu.
pause
exit /b 0

:run
echo   %time%  ruleaza %~1 ...
echo ----- %date% %time% %~1 >> %LOG%
py %~1 >> %LOG% 2>&1
if errorlevel 1 (
    echo   [ERROR] %~1 a esuat - vezi %LOG%
    echo [ERROR] %~1 failed >> %LOG%
    exit /b 1
)
echo   %time%  OK %~1
exit /b 0

:stamp
echo.
echo ---------------------------------------------------------------------------
echo  %date% %time%   %~1
echo ---------------------------------------------------------------------------
echo ----- %date% %time% %~1 >> %LOG%
exit /b 0

:banner
echo.
echo ============================================================================
echo   %~1
echo ============================================================================
exit /b 0

:err
echo.
echo [ERROR] %date% %time% Un pas a esuat; nimic din ce urmeaza nu a rulat. Ultimele linii din %LOG%:
echo ===== ERROR %date% %time% >> %LOG%
powershell -NoProfile -Command "if (Test-Path '%LOG%') { Get-Content '%LOG%' -Encoding UTF8 -Tail 40 }"
echo.
if exist "%BACKUP%" echo Fisierele vechi sunt in %BACKUP% (si copiile .bak din data\eval).
pause
exit /b 1

@echo off
setlocal EnableDelayedExpansion
chcp 65001 >nul
cd /d "%~dp0"
title SPP-Ro dose experiment
if not exist logs mkdir logs

REM ---------------------------------------------------------------------------
REM  Experimentul de doza: SPP{T0} cu 30% sau 50% din documente adnotate (SPP-Ro are 10%).
REM  Aceeasi reteta ca SPP-Ro: acelasi flux (seed 42), aceleasi flag-uri, acelasi generator de reflectii
REM  (qwen-3.8-27b, batch 3); se schimba doar sidecar-ul, care contine setul de 10% + documente benigne.
REM
REM  run_dose.bat 30 candidates   GPU ~30 min, o singura data: candidatii pentru doza maxima (50%)
REM  run_dose.bat 30 generate     API Cerebras: reflectiile pana la doza 30% (reluabil; se opreste cand nu mai e credit)
REM  run_dose.bat 30 status       progresul si costul estimat, fara apeluri API
REM  run_dose.bat 30 trim         CPU ~5 min: data\sidecar\reflections_dose30.parquet
REM  run_dose.bat 30 test         CPU ~3 min: harta usoara da aceleasi documente ca harta completa pe noul sidecar
REM  run_dose.bat 30 train        GPU ~66 h: models\spp_ro_dose30 (reia din ultimul checkpoint)
REM  run_dose.bat 30 eval         ~1 h: run_fixes.bat (toate modelele, inclusiv SPP-Ro-30) + raportul
REM  run_dose.bat 30 all          generate -> trim -> test -> train -> eval
REM  Cu 50 in loc de 30: SPP-Ro-50 (generarea continua dupa bucatile deja facute pentru 30%).
REM  Live din alta fereastra: powershell Get-Content logs\dose30.log -Wait -Tail 30
REM ---------------------------------------------------------------------------
set DOSE=%1
set STAGE=%2
if "%DOSE%"=="" goto :usage
if "%STAGE%"=="" goto :usage
if not "%DOSE%"=="30" if not "%DOSE%"=="50" goto :usage
set FRAC=0.%DOSE%
set /a TARGET=DOSE*15000
set SIDECAR=data/sidecar/reflections_dose%DOSE%.parquet
set OUTDIR=models\spp_ro_dose%DOSE%
set LOG=logs\dose%DOSE%.log
set COMMON=--pack --interval-mins 30 --save-steps 2500 --log-file %LOG%
set SPP_FLAGS=--mode spp --inline --light-inline-map --sidecar %SIDECAR% --mask-assistant-loss --snap-insertion --prefix-tail %COMMON%

if /I "%STAGE%"=="candidates" ( call :candidates & goto :end )
if /I "%STAGE%"=="generate" ( call :generate & goto :end )
if /I "%STAGE%"=="status" ( py src/run_dose_generation.py --dose %FRAC% --status & goto :end )
if /I "%STAGE%"=="trim" ( call :trim & goto :end )
if /I "%STAGE%"=="test" ( call :test & goto :end )
if /I "%STAGE%"=="train" ( call :train & goto :end )
if /I "%STAGE%"=="eval" ( call :eval & goto :end )
if /I "%STAGE%"=="all" (
    call :generate || goto :end
    call :trim || goto :end
    call :test || goto :end
    call :train || goto :end
    call :eval
    goto :end
)
goto :usage

:candidates
echo [%date% %time%] candidati pentru doza maxima (50%%)
py src/build_dose_candidates.py
exit /b %errorlevel%

:generate
echo [%date% %time%] reflectii pana la doza %DOSE%%%
py src/run_dose_generation.py --dose %FRAC%
if %errorlevel% equ 2 (
    echo.
    echo  Nu mai e credit pe cheile din .env. Adauga chei la CEREBRAS_API_KEYS si ruleaza: run_dose.bat %DOSE% generate
    exit /b 2
)
exit /b %errorlevel%

:trim
echo [%date% %time%] sidecar-ul dozei %DOSE%%%: setul de 10%% + toate semnalatele + benigne, doar documente care incap in fereastra
py src/trim_sidecar.py --src data/sidecar/reflections_full.parquet "data/sidecar/dose/reflections_dose_??.parquet" --fit-only --mode benign-only --target %TARGET% --keep-parquet data/sidecar/reflections.parquet --out %SIDECAR%
exit /b %errorlevel%

:test
py src/test_light_inline.py --sidecar %SIDECAR% --n 40000
exit /b %errorlevel%

:train
if not exist %SIDECAR% (
    echo Lipseste %SIDECAR%: ruleaza intai run_dose.bat %DOSE% trim
    exit /b 1
)
if exist %OUTDIR%\model.safetensors (
    echo %OUTDIR% exista deja, sar antrenarea.
    exit /b 0
)
echo [%date% %time%] SPP-Ro-%DOSE%: 50.000 pasi de la zero, packing (~66 h)
if exist %OUTDIR%\checkpoints\checkpoint-* (
    echo        Reiau din ultimul checkpoint ...
    py src/train_scale_pretrain.py %SPP_FLAGS% --steps 50000 --resume --output-dir models/spp_ro_dose%DOSE% --repo-id flaviussteff/spp-ro-dose%DOSE%
) else (
    py src/train_scale_pretrain.py %SPP_FLAGS% --steps 50000 --from-scratch --output-dir models/spp_ro_dose%DOSE% --repo-id flaviussteff/spp-ro-dose%DOSE%
)
exit /b %errorlevel%

:eval
echo [%date% %time%] evaluari (toate modelele prezente, inclusiv SPP-Ro-%DOSE%)
call run_fixes.bat
exit /b %errorlevel%

:usage
echo Folosire: run_dose.bat 30^|50 candidates^|generate^|status^|trim^|test^|train^|eval^|all
exit /b 1

:end
endlocal

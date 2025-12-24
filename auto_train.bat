@echo off
title Deepfake Egitim Robotu 🤖
color 0a

:loop
cls
echo ========================================================
echo   KAAN DEEPFAKE PROJESI - EGITIM MODU (7/24)
echo ========================================================
echo.
echo [Sistem] Egitim baslatiliyor/devam ettiriliyor...
echo [Bilgi]  Eger hata verirse 10 saniye sonra otomatik tekrar dener.
echo.

:: Sanal ortami aktif et
call .\venv\Scripts\activate

:: Egitim kodunu calistir
python src\train.py

:: Eger kod buraya gelirse, hata verip kapanmis veya bitmis demektir
echo.
echo !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
echo [UYARI] Script durdu! Beklenmeyen bir durum oldu.
echo         10 saniye icinde otomatik olarak yeniden baslatilacak.
echo         Durdurmak icin pencereyi kapatin veya CTRL+C yapin.
echo !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
echo.

:: 10 saniye bekle
timeout /t 10

:: Basa don
goto loop
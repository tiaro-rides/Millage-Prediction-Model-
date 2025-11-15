@echo off
echo Adding Git to PATH...
set PATH=%PATH%;C:\Program Files\Git\bin
git --version
echo.
echo Initializing repository...
git init
git add .
git commit -m "Initial commit: Car Fuel Economy Predictor ML project"
echo.
echo Repository ready! Create GitHub repo and run:
echo git remote add origin https://github.com/yourusername/repo-name.git
echo git branch -M main
echo git push -u origin main
pause
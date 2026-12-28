@ECHO 
C:
CD  C:\\Users\\SFIS_USER\\anaconda3\\envs\\amr\\Scripts
Call activate.bat

CD /D D:
CD D:\\richard\\AMR_Main
python AMR_main.py
if %errorlevel% == 0 (
    echo Python execution succeeded.
) else (
    echo Python execution failed.
    exit
)
exit
ECHO finish
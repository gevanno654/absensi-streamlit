# run.py
import subprocess
import sys
import os

def install_requirements():
    """Install required packages"""
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])

if __name__ == "__main__":
    # Install requirements if needed
    if not os.path.exists("requirements_installed.flag"):
        print("Installing requirements...")
        install_requirements()
        open("requirements_installed.flag", "w").close()
    
    # Run Streamlit app
    os.system("streamlit run app.py")